"""Compare the compiled interface before weights enter PPO or AMP modules."""
from copy import deepcopy

from application.training import policy_interface as abi

CHECKPOINT_KEY = 'unitport_policy_interface'


def evaluation_policy(runner, *, device, stochastic):
    """Keep modular RSL observations intact; retain the legacy AMP adapter."""
    if hasattr(runner.alg, 'actor'):
        policy = runner.get_inference_policy(device=device)
        return lambda obs: policy(obs, stochastic_output=stochastic), lambda obs: obs
    model = getattr(runner.alg, 'actor_critic', None)
    if model is None:
        raise ValueError('policy_evaluation_runner_unsupported')
    from application.training.amp.utils.torch_bridge import normalize_obs
    model.eval()
    return (model.act if stochastic else model.act_inference), normalize_obs


#: rsl_rl EmpiricalNormalization's eps (rsl-rl-lib 5.0.1 modules/normalization.py): forward is (x - _mean) / (_std + eps).
RSL_NORMALIZER_EPS = 1e-2

#: The checkpoint shapes ``load_actor`` reads (training_pipeline_design.md §5.5), by the key that holds the actor:
#: rsl_rl's modular PPO save, rsl_rl's Distillation (student) save, the vendored AMP runner's ActorCritic save.
ACTOR_SOURCES = (('actor_state_dict', 'rsl_rl'), ('student_state_dict', 'student'), ('model_state_dict', 'amp'))


def actor_source(checkpoint):
    """``(family, state)``: which save this is and the state dict that holds its actor and its obs normalizer.

    ``rsl_rl`` / ``student``: an rsl_rl MLPModel / RNNModel / CNNModel state (``mlp.*``, ``rnn.rnn.*``, ``cnns.*``,
    ``obs_normalizer.*``). ``amp``: the vendored ActorCritic (``actor.*``, ``obs_normalizer.*``, ``critic.*``)."""
    if isinstance(checkpoint, dict):
        for key, family in ACTOR_SOURCES:
            if key in checkpoint:
                state = checkpoint[key]
                if not isinstance(state, dict):
                    raise ValueError(f"{key!r} is not a dict (got {type(state).__name__})")
                return family, state
    have = list(checkpoint.keys()) if isinstance(checkpoint, dict) else type(checkpoint).__name__
    raise ValueError("Checkpoint is neither an rsl_rl OnPolicyRunner save (expected 'actor_state_dict'), an rsl_rl "
                     "Distillation save (expected 'student_state_dict') nor an AMP AMPOnPolicyRunner save "
                     f"(expected 'model_state_dict'). Got: {have}")


def actor_weights(checkpoint):
    """``(stripped actor state, format)`` with the keys the exporter's rebuilt modules load: an MLP as a flat
    ``nn.Sequential`` (``0.weight`` ...), a recurrent actor as ``rnn.*`` + ``mlp.*``. The observation normalizer and
    the exploration distribution are left out (``actor_normalizer`` reads the former)."""
    family, state = actor_source(checkpoint)
    if family == 'amp':
        actor = {k[len('actor.'):]: v for k, v in state.items() if k.startswith('actor.')}
        if not actor:
            raise ValueError("model_state_dict has no 'actor.*' keys — the ActorCritic format may have changed. "
                             f"Available keys: {list(state.keys())}")
        return actor, 'amp_actor_critic'
    label = 'actor_state_dict' if family == 'rsl_rl' else 'student_state_dict'
    # rsl_rl RNNModel: RNNModel.rnn is an RNN wrapper whose .rnn is the torch GRU/LSTM, so its keys are rnn.rnn.*;
    # normalised to the vendored recurrent layout (rnn.* + mlp.*).
    if any(k.startswith('rnn.rnn.') and k.endswith('weight_ih_l0') for k in state):
        stripped = {}
        for k, v in state.items():
            if k.startswith('rnn.rnn.'):
                stripped['rnn.' + k[len('rnn.rnn.'):]] = v
            elif k.startswith('mlp.'):
                stripped[k] = v
        return stripped, family + '_rnnmodel'
    mlp = {k[len('mlp.'):]: v for k, v in state.items() if k.startswith('mlp.')}
    if not mlp:
        raise ValueError(f"{label} has no 'mlp.*' keys — the MLPModel format may have changed. "
                         f"Available keys: {list(state.keys())}")
    return mlp, family + '_mlpmodel'


def actor_normalizer(checkpoint):
    """``{"mean", "den"}`` (each ``[1, obs_dim]`` float32) of the actor's observation normalizer, or None.

    The weights decide: a model trained with ``obs_normalization`` saves ``obs_normalizer._mean`` / ``_std``, one
    trained without saves none. The normalized input is ``(obs - mean) / den`` with ``den = std + eps``."""
    import torch
    _, state = actor_source(checkpoint)
    if not any(key.startswith('obs_normalizer.') for key in state):
        return None
    mean, std = state.get('obs_normalizer._mean'), state.get('obs_normalizer._std')
    if not isinstance(mean, torch.Tensor) or not isinstance(std, torch.Tensor) or mean.dim() != 2 \
            or mean.shape[0] != 1 or tuple(std.shape) != tuple(mean.shape):
        raise ValueError('policy_export_normalizer_state_unsupported')
    return {'mean': mean.detach().to(torch.float32).clone(),
            'den': (std.detach().to(torch.float32) + RSL_NORMALIZER_EPS).clone()}


def _read_checkpoint(pt):
    if isinstance(pt, dict):
        return pt
    import torch
    # A trainer artifact of this run (or a Library bundle the user picked): weights_only would reject the
    # runner's legitimate pickled extras (infos, normalizers), as the exporter's own load does.
    return torch.load(str(pt), map_location='cpu', weights_only=False)


def load_actor(pt, *, activation='elu', cnn_record=None, cts_record=None):
    """``(actor, normalizer, layout)`` from a checkpoint path or an already-loaded checkpoint dict.

    ONE loader for every policy this platform exports or distils from (training_pipeline_design.md §5.5): rsl_rl
    modular PPO (``actor_state_dict``), the vendored AMP runner (``model_state_dict`` ``actor.*``, with the optional
    observation normalizer of §4.4) and an rsl_rl Distillation student (``student_state_dict``).

    ``actor`` is an eval-mode module computing the deterministic action mean from NORMALIZED observations (a
    recurrent actor takes and returns its hidden state; a CNN actor takes its images after ``obs``); ``normalizer``
    is ``actor_normalizer(...)``; ``layout`` carries ``format``, ``obs_dim``, ``action_dim``, ``hidden_dims``,
    ``activation`` and ``recurrent`` (``rnn_type``, ``hidden_size``, ``num_layers``; None for a feed-forward actor).
    The shapes come from the saved tensors, never from agent.yaml (see ``onnx_export``)."""
    from application.training.isaac_lab import onnx_export as X
    from application.training import cts_net, cts_plan
    checkpoint = _read_checkpoint(pt)
    family, state = actor_source(checkpoint)
    if family != 'amp' and cts_net.is_cts_state(state):
        # LDR-8c: a teacher-student actor yields its student and the shared head; the teacher is never rebuilt.
        if cts_record is None:
            raise ValueError(f'a teacher-student actor needs the launcher record of its student ({cts_plan.RUN_RECORD})')
        rec = cts_plan.check_record(cts_record)
        module = cts_net.student_from_state(state, rec, replace_pool=X.export_pools)
        normalizer = actor_normalizer(checkpoint)
        if normalizer is not None and tuple(normalizer['mean'].shape) != (1, rec['obs_dim']):
            raise ValueError('policy_export_normalizer_state_unsupported')
        return module, normalizer, dict(
            format=family + '_cts', obs_dim=rec['obs_dim'], action_dim=rec['action_dim'],
            hidden_dims=list(rec['head_hidden_dims']), activation=str(rec.get('activation') or activation),
            recurrent=None, cts='student',
            image_inputs=[{'name': i['group'], 'shape': list(i['shape'])} for i in rec.get('images') or []])
    if family != 'amp' and any(k.startswith('cnns.') for k in state):
        if cnn_record is None:
            raise ValueError('a CNN actor needs the launcher record of its encoders (unitport_cnn.json)')
        module, meta = X._cnn_actor({'actor_state_dict': state}, cnn_record,
                                    str(cnn_record.get('activation') or activation))
        # A CNN actor's normalizer covers only its 1-D part; folding refuses it (fold_actor_normalizer).
        return module, None, dict(meta, format=family + '_cnnmodel', recurrent=None)
    normalizer = actor_normalizer(checkpoint)
    stripped, fmt = actor_weights(checkpoint)
    if X._detect_recurrent(stripped):
        module, spec = X._build_recurrent_actor(stripped, activation)
        layout = dict(format=fmt, obs_dim=spec['input_size'], action_dim=spec['action_dim'],
                      hidden_dims=spec['hidden_dims'], activation=activation,
                      recurrent=dict(rnn_type=spec['rnn_type'], hidden_size=spec['hidden_size'],
                                     num_layers=spec['num_layers']))
    else:
        obs_dim, hidden_dims, action_dim = X._infer_dims_from_stripped_sd(stripped)
        module = X._build_actor_mlp(obs_dim, action_dim, hidden_dims, activation)
        module.load_state_dict(stripped, strict=True)
        module.eval()
        layout = dict(format=fmt, obs_dim=obs_dim, action_dim=action_dim, hidden_dims=hidden_dims,
                      activation=activation, recurrent=None)
    if normalizer is not None and tuple(normalizer['mean'].shape) != (1, layout['obs_dim']):
        raise ValueError('policy_export_normalizer_state_unsupported')
    return module, normalizer, layout


def _actor_normalized(agent):
    """The trained actor's obs_normalization flag from agent.yaml; anything but a bool is unverified."""
    flag = agent['actor'].get('obs_normalization') if isinstance(agent, dict) and isinstance(agent.get('actor'), dict) else None
    if flag not in (True, False) or not isinstance(flag, bool):
        raise ValueError('policy_export_normalizer_config_unverified')
    return flag


def fold_actor_normalizer(module, checkpoint, agent=None):
    """The exported actor with the run's observation normalizer in front as constants (consumers feed raw observations).

    The weights decide: a model stores obs_normalizer buffers only when it trained with obs_normalization, and
    an agent.yaml that says otherwise is refused. The rsl_rl MLPModel / RNNModel, the AMP ActorCritic and a
    distilled student are folded alike: their normalizer covers the whole flat observation, the first input of
    every exported actor (``actor_normalizer``, the one reader ``load_actor`` uses too)."""
    try:
        _, state = actor_source(checkpoint)
    except ValueError:
        return module
    if not any(key.startswith('obs_normalizer.') for key in state):
        return module
    if agent is not None and not _actor_normalized(agent):
        raise ValueError('policy_export_normalizer_config_unverified')
    import torch
    if getattr(module, 'unitport_cts_student', False) is True:
        # A teacher-student student: its normalizer covers the whole flat observation; images stay raw inputs.
        from application.training import cts_net
        folded_by = actor_normalizer(checkpoint)
        return cts_net.fold(module, folded_by['mean'], folded_by['den'])
    if any(key.startswith('cnns.') for key in state):
        raise ValueError('policy_export_normalizer_layout_unsupported')
    folded_by = actor_normalizer(checkpoint)
    mean, den = folded_by['mean'], folded_by['den']

    class FoldedActor(torch.nn.Module):
        unitport_folded_normalizer = True

        def __init__(self, inner):
            super().__init__()
            self.inner = inner
            self.register_buffer('obs_mean', mean)
            self.register_buffer('obs_den', den)

        # Named hidden-state inputs, not *rest: torch.export (torch.onnx.export's default from torch 2.9) reads a
        # varargs signature as one tuple input, which no longer matches the per-name dynamic axes of h_in / c_in.
        def forward(self, obs, h_in=None, c_in=None):
            x = (obs - self.obs_mean) / self.obs_den
            if h_in is None:
                return self.inner(x)
            if c_in is None:
                return self.inner(x, h_in)
            return self.inner(x, h_in, c_in)

    folded = FoldedActor(module)
    folded.eval()
    return folded


def export_normalizer_proof(checkpoint, agent, module):
    """Prove what the exported graph does with observations: no normalizer, or the declared actor one folded in."""
    sealed = checkpoint.get(CHECKPOINT_KEY)
    if sealed is None:
        return {}
    body = interface_body(sealed)
    declared = [row for row in body['training']['normalizers'] if row['scope'] == 'actor']
    try:
        _, state = actor_source(checkpoint)
    except ValueError:
        raise ValueError('policy_export_normalizer_state_unsupported') from None
    inner = module.inner if getattr(module, 'unitport_folded_normalizer', False) is True else module
    if any('norm' in type(child).__name__.lower() for child in inner.modules()):
        raise ValueError('policy_export_normalizer_layout_unsupported')
    if not _actor_normalized(agent):
        if any('normalizer' in key or 'running_mean' in key or 'running_var' in key for key in state):
            raise ValueError('policy_export_normalizer_state_unsupported')
        if declared or inner is not module:
            raise ValueError('policy_export_normalizer_layout_unsupported')
        return {'policy_interface_normalizers': {'layout': [], 'embedded': True}, 'policy_interface': deepcopy(sealed)}
    if 'obs_normalizer._mean' not in state or 'obs_normalizer._std' not in state:
        raise ValueError('policy_export_normalizer_config_unverified')
    import torch
    mean = state['obs_normalizer._mean'].detach().to(torch.float32)
    den = state['obs_normalizer._std'].detach().to(torch.float32) + RSL_NORMALIZER_EPS
    expected = [dict(name='actor', scope='actor', kind='EmpiricalNormalization', shape=[int(mean.shape[1])])]
    if inner is module or declared != expected:
        raise ValueError('policy_export_normalizer_layout_unsupported')
    if not torch.equal(module.obs_mean, mean) or not torch.equal(module.obs_den, den):
        raise ValueError('policy_export_normalizer_state_unsupported')
    return {'policy_interface_normalizers': {'layout': deepcopy(declared), 'embedded': True}, 'policy_interface': deepcopy(sealed)}


def interface_body(sealed):
    body = {key: deepcopy(sealed[key]) for key in ('schema', 'actor', 'training')}
    abi.verify(body, sealed, projection='training', required=True)
    return body


def _width(rows):
    return sum(row['dim'] * row['history_length'] for row in rows)


def _runtime_values_equal(actual, expected):
    import torch
    from application.training.amp.utils.torch_bridge import as_torch
    measured = torch.as_tensor(actual) if isinstance(actual, (int, float)) and not isinstance(actual, bool) else as_torch(actual)
    wanted = torch.as_tensor(expected, dtype=measured.dtype, device=measured.device)
    return torch.equal(measured, torch.broadcast_to(wanted, measured.shape))


def validate_action_runtime(action, declared):
    """Check the actual affine action and solver actuator buffers in bound order."""
    import re
    from application.training.amp.utils.torch_bridge import as_torch
    asset = action._asset
    ids = action._joint_ids
    plan = action.cfg.ira_execution
    rows = {row['address']: row for row in plan['joints']}
    pd = abi.pd_for_addresses({'schema': 'unitport/ira_pd@1', 'by_address': {key: row['pd'] for key,row in rows.items() if 'pd' in row}}, declared['joint_sdk_names'])
    if pd != declared['pd_param']:
        raise ValueError('policy_runtime_pd_input_mismatch')
    # What each column commands is the plan's: a joint_target action declares it, a joint-position one has none.
    kinds = [rows[address].get('drive', 'position') for address in declared['joint_sdk_names']]
    mixed = 'velocity' in kinds
    if declared['type'] != ('joint_target' if mixed else 'joint_position') or declared.get('target_kind') != (kinds if mixed else None):
        raise ValueError('policy_runtime_action_kind_mismatch')
    if declared.get('omega_v') != ([rows[address]['pd'].get('omega_v') for address in declared['joint_sdk_names']] if mixed else None):
        raise ValueError('policy_runtime_pd_input_mismatch')
    if not _runtime_values_equal(action._scale, declared['scale']):
        raise ValueError('policy_runtime_action_scale_mismatch')
    expected_offset = declared['default_joint_pos'] if declared['offset_mode'] == 'default_joint_pos' else 0.0
    if not _runtime_values_equal(action._offset, expected_offset):
        raise ValueError('policy_runtime_action_offset_mismatch')
    if not _runtime_values_equal(as_torch(asset.data.default_joint_pos)[:, ids], declared['default_joint_pos']):
        raise ValueError('policy_runtime_default_pose_mismatch')
    if not _runtime_values_equal(as_torch(asset.data.joint_effort_limits)[:, ids], declared['effort_limit']):
        raise ValueError('policy_runtime_effort_limit_mismatch')
    if declared['clip'] is not None and not _runtime_values_equal(action._clip, declared['clip']):
        raise ValueError('policy_runtime_action_clip_mismatch')
    delay = getattr(action.cfg, 'delay_substeps', None)
    if delay is not None:
        # training-only actuator delay: not in the sealed interface, but the term must run what was compiled
        bounds = tuple(delay)
        whole = len(bounds) == 2 and all(isinstance(v, int) and not isinstance(v, bool) for v in bounds)
        if not whole or not 0 <= bounds[0] <= bounds[1] <= 2 * int(action._env.cfg.decimation) \
                or getattr(action, '_delay_range', None) != bounds \
                or tuple(getattr(action, '_delay_buffer').shape[:1]) != (bounds[1] + 1,):
            raise ValueError('policy_runtime_action_delay_mismatch')
    for index, name in enumerate(action._joint_names):
        configs = [cfg for cfg in asset.cfg.actuators.values() if any(re.fullmatch(pattern, name) for pattern in cfg.joint_names_expr)]
        if len(configs) != 1:
            raise ValueError('policy_runtime_actuator_binding_ambiguous: ' + name)
        for field in ('stiffness', 'damping'):
            expected = getattr(configs[0], field)
            if isinstance(expected, dict):
                values = [value for pattern,value in expected.items() if re.fullmatch(pattern,name)]
                if len(values) != 1:
                    raise ValueError('policy_runtime_actuator_parameter_ambiguous: ' + name)
                expected = values[0]
            actual = as_torch(getattr(asset.data, 'joint_' + field))[:, ids][:, index]
            if not _runtime_values_equal(actual, expected):
                raise ValueError('policy_runtime_' + field + '_mismatch: ' + name)


def _populated_default(func, key, actual):
    """Isaac Lab 3.0's managers copy a term's omitted keyword defaults into its params (manager_base
    ``_populate_term_defaults``, absent in 2.3): such a key is the function's own default, not a compiled
    parameter, and is accepted only while it still holds that default."""
    import inspect
    if inspect.isclass(func):
        func = func.__call__
    try:
        parameter = inspect.signature(func).parameters.get(key)
    except (TypeError, ValueError):
        return False
    if (parameter is None or parameter.default is inspect.Parameter.empty
            or parameter.kind not in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)):
        return False
    default = parameter.default
    entity = ('name', 'joint_names', 'body_names')
    if all(hasattr(default, field) for field in entity):
        # a SceneEntityCfg is resolved in place (ids filled); what it selects is its name and its name lists
        return all(getattr(actual, field, None) == getattr(default, field) for field in entity)
    return actual == default


def validate_environment(env, sealed):
    """Compare the constructed manager's complete ordered terms and clock."""
    import math
    import torch
    body = interface_body(sealed)
    base = env.unwrapped
    manager = base.observation_manager
    for group, rows in (('policy',body['actor']['observations']),('critic',body['training']['critic_observations'])):
        names = [row['name'] for row in rows]
        if manager.active_terms.get(group,[]) != names:
            raise ValueError('policy_runtime_observation_order_mismatch: '+group)
        dims = manager.group_obs_term_dim[group]
        if len(dims) != len(rows):
            raise ValueError('policy_runtime_observation_count_mismatch')
        configs = manager._group_obs_term_cfgs[group]
        if len(configs) != len(rows):
            raise ValueError('policy_runtime_observation_count_mismatch')
        for row, shape, cfg in zip(rows,dims,configs):
            if math.prod(shape) != row['dim'] * row['history_length']:
                raise ValueError('policy_runtime_observation_width_mismatch: '+row['name'])
            function = getattr(cfg.func,'__name__',None)
            if row['source'] == 'constant':
                from application.training.isaac_lab.task_targets import constant_target_values
                if constant_target_values(function, cfg.params) != row['values']:
                    raise ValueError('policy_runtime_constant_values_mismatch: ' + row['name'])
                expected_function = function
            else:
                expected_function = row['source'].rsplit('.',1)[-1]
            from application.training.observation_semantics import TRAINING_WRAPPERS
            if TRAINING_WRAPPERS.get(function, function) != expected_function:
                raise ValueError('policy_runtime_observation_source_mismatch: '+row['name'])
            actual_reference = getattr(cfg.func, '__module__', '') + ':' + function
            if function in TRAINING_WRAPPERS:
                # the training-only wrapper is emitted into the env cfg; it deploys as the function it wraps
                expected_reference = 'unitport_env_cfg:' + function
            elif row['source'].startswith('isaaclab.envs.mdp.'):
                from application.training.observation_semantics import observation_runtime_reference
                expected_reference = observation_runtime_reference(row['name'])
            else:
                expected_reference = 'unitport_env_cfg:' + expected_function
            if actual_reference != expected_reference:
                raise ValueError('policy_runtime_observation_source_mismatch: '+row['name'])
            scale = cfg.scale if cfg.scale is not None else 1.0
            actual_scale = torch.as_tensor(scale)
            expected_scale = torch.as_tensor(row['scale'], dtype=actual_scale.dtype, device=actual_scale.device)
            if not torch.equal(actual_scale, expected_scale):
                raise ValueError('policy_runtime_observation_scale_mismatch: '+row['name'])
            clip = list(cfg.clip) if cfg.clip is not None else None
            if clip != row['clip'] or max(cfg.history_length,1) != row['history_length']:
                raise ValueError('policy_runtime_observation_processing_mismatch: '+row['name'])
            declared = row.get('params', {})
            if set(declared) - set(cfg.params) or any(not _populated_default(cfg.func, key, cfg.params[key])
                                                      for key in set(cfg.params) - set(declared)):
                raise ValueError('policy_runtime_observation_params_mismatch: '+row['name'])
            for key,value in row.get('params',{}).items():
                actual = cfg.params[key]
                if key == 'asset_cfg':
                    actual = {field: getattr(actual, field) for field in value}
                if actual != value:
                    raise ValueError('policy_runtime_observation_params_mismatch: '+row['name'])
    clock=body['actor']['clock']
    if base.cfg.sim.dt != clock['sim_dt'] or base.cfg.decimation != clock['decimation'] or base.step_dt != clock['step_dt']:
        raise ValueError('policy_runtime_clock_mismatch')
    action=base.action_manager.get_term('joint_pos')
    plan=action.cfg.ira_execution
    if abi.ira_execution_fingerprint(plan) != body['actor']['model']['ira_sha256']:
        raise ValueError('policy_runtime_action_model_mismatch')
    bindings={row['address']:row['name'] for row in plan['joints']}
    if action._joint_names != [bindings[address] for address in body['actor']['action']['joint_sdk_names']]:
        raise ValueError('policy_runtime_action_order_mismatch')
    scale = action.cfg.scale
    if isinstance(scale, dict):
        # a per-joint scale is keyed by the emitted joint_names (escaped names); the ABI lists it in address order
        import re
        keys = [re.escape(bindings[address]) for address in body['actor']['action']['joint_sdk_names']]
        if set(scale) != set(keys):
            raise ValueError('policy_runtime_action_processing_mismatch')
        scale = [scale[key] for key in keys]
    if scale != body['actor']['action']['scale'] or action.cfg.clip != body['actor']['action']['clip']:
        raise ValueError('policy_runtime_action_processing_mismatch')
    validate_action_runtime(action, body['actor']['action'])


def validate_runner_layout(runner, sealed):
    """Cross-check frozen layout against constructed networks, not saved weights."""
    import torch
    interface = interface_body(sealed)
    algorithm = runner.alg
    if getattr(algorithm, 'unitport_distillation', False) is True:
        # A distillation run trains the actor alone (routed_distillation): the sealed critic rows have no network.
        models = {'actor': algorithm.student}
        dims = {'actor': algorithm.student.obs_dim}
        normalizers = {'actor': (getattr(algorithm.student, 'obs_normalizer', None),
                                 getattr(algorithm.student, 'obs_normalization', False))}
    elif hasattr(algorithm, 'actor') and hasattr(algorithm, 'critic'):
        models = {'actor': algorithm.actor, 'critic': algorithm.critic}
        dims = {'actor': models['actor'].obs_dim, 'critic': models['critic'].obs_dim}
        normalizers = {scope: (getattr(model, 'obs_normalizer', None), getattr(model, 'obs_normalization', False))
                       for scope, model in models.items()}
    elif hasattr(algorithm, 'actor_critic'):
        model = algorithm.actor_critic
        models = {'actor': model.actor, 'critic': model.critic}
        dims = {key: next(layer.in_features for layer in network.modules() if isinstance(layer, torch.nn.Linear)) for key,network in models.items()}
        # The vendored AMP ActorCritic keeps both normalizers beside its two MLPs (training_pipeline_design.md §4.4).
        flag = getattr(model, 'obs_normalization', False)
        normalizers = {'actor': (getattr(model, 'obs_normalizer', None), flag),
                       'critic': (getattr(model, 'critic_obs_normalizer', None), flag)}
    else:
        raise ValueError('policy_runner_layout_unsupported')
    if dims['actor'] != _width(interface['actor']['observations']) or (
            'critic' in dims and dims['critic'] != _width(interface['training']['critic_observations'])):
        raise ValueError('policy_runner_observation_width_mismatch')
    observed_normalizers = []
    for scope in models:
        normalizer, normalized = normalizers[scope]
        if normalized:
            mean = getattr(normalizer, '_mean', None)
            if not isinstance(mean, torch.Tensor):
                raise ValueError('policy_runner_normalizer_unverified')
            observed_normalizers.append(dict(name=scope, scope=scope, kind=type(normalizer).__name__, shape=[dims[scope]]))
        elif normalizer is not None and not isinstance(normalizer, torch.nn.Identity):
            raise ValueError('policy_runner_normalizer_unverified')
    if hasattr(algorithm, 'amp_normalizer'):
        normalizer = algorithm.amp_normalizer
        mean = getattr(normalizer, 'mean', None)
        if mean is None or not hasattr(mean, 'shape'):
            raise ValueError('policy_runner_amp_normalizer_unverified')
        observed_normalizers.append(dict(name='amp', scope='amp', kind=type(normalizer).__name__, shape=list(mean.shape)))
    expected_normalizers = interface['training']['normalizers']
    if 'critic' not in models:
        expected_normalizers = [row for row in expected_normalizers if row['scope'] == 'actor']
    if observed_normalizers != expected_normalizers:
        raise ValueError('policy_runner_normalizer_mismatch')
    recurrent = [module for module in models['actor'].modules() if isinstance(module, (torch.nn.GRU, torch.nn.LSTM))]
    if len(recurrent) > 1:
        raise ValueError('policy_runner_recurrent_layout_unsupported')
    observed = None if not recurrent else dict(type='lstm' if isinstance(recurrent[0],torch.nn.LSTM) else 'gru',num_layers=recurrent[0].num_layers,hidden_size=recurrent[0].hidden_size)
    if observed != interface['actor']['recurrent']:
        raise ValueError('policy_runner_recurrent_mismatch')
    output = [layer.out_features for layer in models['actor'].modules() if isinstance(layer,torch.nn.Linear)]
    if not output or output[-1] != len(interface['actor']['action']['joint_sdk_names']):
        raise ValueError('policy_runner_action_width_mismatch')
    return interface


def stamp_checkpoint(runner, checkpoint):
    expected = getattr(runner, '_unitport_policy_interface', None)
    if expected is None:
        return checkpoint
    validate_runner_layout(runner, expected)
    if not isinstance(checkpoint, dict):
        raise ValueError('policy_checkpoint_shape_invalid')
    return dict(checkpoint, **{CHECKPOINT_KEY: deepcopy(expected)})


def guard_checkpoint(runner, checkpoint, *, warm=False):
    expected = getattr(runner, '_unitport_policy_interface', None)
    if expected is None:
        return None
    body = validate_runner_layout(runner, expected)
    if not isinstance(checkpoint, dict):
        raise ValueError('policy_checkpoint_shape_invalid')
    return abi.verify(body, checkpoint.get(CHECKPOINT_KEY), projection='actor' if warm else 'training', required=True)


def install(runner, sealed, *, required, modular):
    """RSL save hook runs before its torch.save and external logger upload."""
    if not required and sealed is None:
        return False
    if sealed is None:
        raise ValueError('policy_interface_missing')
    validate_runner_layout(runner, sealed)
    runner._unitport_policy_interface = deepcopy(sealed)
    if modular:
        save, load = runner.alg.save, runner.alg.load
        def guarded_save(*args, **kwargs):
            return stamp_checkpoint(runner, save(*args, **kwargs))
        def guarded_load(checkpoint, load_cfg=None, strict=True):
            warm = isinstance(load_cfg, dict) and load_cfg.get('actor') is True and not any(load_cfg.get(key) for key in ('critic','optimizer','iteration','rnd'))
            guard_checkpoint(runner, checkpoint, warm=warm)
            return load(checkpoint, load_cfg, strict)
        runner.alg.save, runner.alg.load = guarded_save, guarded_load
    return True


def load_modular_checkpoint(runner, path, *, warm):
    """Use the existing safe deserializer for both resume and actor-only loads."""
    from application.training._ckpt_safety import load_checkpoint_safely
    checkpoint = load_checkpoint_safely(path)
    guard_checkpoint(runner, checkpoint, warm=warm)
    config = {'actor':True,'critic':False,'optimizer':False,'iteration':False,'rnd':False} if warm else None
    iteration = runner.alg.load(checkpoint, config, True)
    runner.current_learning_iteration = checkpoint['iter'] if iteration else 0
    return checkpoint.get('infos')


LAYOUT_KEY = 'unitport_obs_layout'
DEPLOY_META = 'deploy_meta.json'


def read_layout_stamp(*dirs):
    """The compiled observation-layout stamp (deploy_meta.obs_layout.warm_stamp) from the first run directory holding
    deploy_meta.json; None when no directory has one or the compile predates the stamp."""
    import json
    import os
    for d in dirs:
        path = os.path.join(d, DEPLOY_META) if d else ''
        if path and os.path.isfile(path):
            with open(path, encoding='utf-8') as fh:
                stamp = ((json.load(fh).get('obs_layout') or {}).get('warm_stamp'))
            return deepcopy(stamp) if isinstance(stamp, dict) and stamp.get('fingerprint') else None
    return None


def describe_layout_change(stored, expected):
    """Name what differs between two warm stamps: per actor group, terms added / removed / resized / reparameterised."""
    out = []
    old, new = stored.get('terms') or {}, expected.get('terms') or {}
    for group in sorted(set(old) | set(new)):
        a = {row[0]: row[1:] for row in old.get(group) or []}
        b = {row[0]: row[1:] for row in new.get(group) or []}
        if group not in old or group not in new:
            out.append(f'group {group} ' + ('added' if group not in old else 'removed'))
            continue
        out += [f'{group}.{n} added' for n in b if n not in a]
        out += [f'{group}.{n} removed' for n in a if n not in b]
        for n in a:
            if n in b and a[n] != b[n]:
                out.append(f'{group}.{n} dim {a[n][0]} -> {b[n][0]}' if a[n][0] != b[n][0] else f'{group}.{n} changed')
        if not any(o.startswith(group + '.') for o in out) and [r[0] for r in old[group]] != [r[0] for r in new[group]]:
            out.append(f'{group} term order changed')
    return '; '.join(out) or 'observation layout changed'


def check_layout_stamp(expected, stored):
    """A checkpoint loads only into the observation layout it was trained on. Sensor-model knobs (exact vs sensor rays,
    noise, rate, latency) are not layout. A checkpoint without a stamp is unverified, never a match."""
    if stored is None:
        return dict(verified=False, legacy=True)
    if not isinstance(stored, dict) or not isinstance(stored.get('fingerprint'), str):
        raise ValueError('obs_layout_stamp_invalid')
    if stored['fingerprint'] != expected['fingerprint']:
        raise ValueError('obs_layout_mismatch: ' + describe_layout_change(stored, expected))
    return dict(verified=True, legacy=False)


def install_layout_stamp(runner, stamp, *, log=print):
    """Record ``stamp`` in every checkpoint the algorithm saves and check it on every load (resume or warm start)."""
    if stamp is None or not (hasattr(runner.alg, 'save') and hasattr(runner.alg, 'load')):
        return False
    runner._unitport_obs_layout = deepcopy(stamp)
    save, load = runner.alg.save, runner.alg.load

    def stamped_save(*args, **kwargs):
        out = save(*args, **kwargs)
        return dict(out, **{LAYOUT_KEY: deepcopy(stamp)}) if isinstance(out, dict) else out

    def checked_load(checkpoint, load_cfg=None, strict=True):
        found = check_layout_stamp(stamp, checkpoint.get(LAYOUT_KEY) if isinstance(checkpoint, dict) else None)
        log('[UnitPort][LAYOUT] checkpoint observation layout ' +
            ('matches' if found['verified'] else 'not recorded (older run): unverified, tensor shapes still checked'),
            flush=True)
        return load(checkpoint, load_cfg, strict)

    runner.alg.save, runner.alg.load = stamped_save, checked_load
    return True
