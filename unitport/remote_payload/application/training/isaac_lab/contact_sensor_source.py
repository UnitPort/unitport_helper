"""Owned Newton adapter emitted into the configuration sent to the trainer.

Isaac Lab 3.0 GA (Newton exists only on il3) accepts one prim_path on SensorBase, while
NewtonManager accepts a list of sensing-body paths. Keep the former as the
robot/environment anchor and use the latter for the exact selected bodies.
"""

CONTACT_SENSOR_SOURCE = r'''
import re as _unitport_re
from isaaclab.sensors.sensor_base import SensorBase as _UnitPortSensorBase
from isaaclab_newton.sensors.contact_sensor.contact_sensor import ContactSensor as _UnitPortNewtonContactSensor
from isaaclab_newton.sensors.contact_sensor.contact_sensor_cfg import ContactSensorCfg as _UnitPortNewtonContactSensorCfg
from isaaclab_newton.physics.newton_manager import NewtonManager as _UnitPortNewtonManager


class UnitPortContactSensor(_UnitPortNewtonContactSensor):
    """Select verified USD body paths without flattening the robot hierarchy."""

    def _initialize_impl(self):
        try:
            relative = self.cfg.body_paths
            names = self.cfg.body_names
            if (not relative or len(relative) != len(names)
                    or len(set(relative)) != len(relative) or len(set(names)) != len(names)
                    or self.cfg.sensor_shape_prim_expr):
                raise ValueError("Invalid or ambiguous UnitPort contact body selection")
            for path in relative:
                if (not isinstance(path, str) or path.startswith("/")
                        or any(c in path for c in "*?[]\\")
                        or (path and any(p in ("", ".", "..") for p in path.split("/")))):
                    raise ValueError("Contact body paths must be exact USD paths relative to Robot")
            _UnitPortSensorBase._initialize_impl(self)
            if self.cfg.force_threshold is None:
                self.cfg.force_threshold = 0.0
            self._generate_force_matrix = bool(
                self.cfg.filter_prim_paths_expr or self.cfg.filter_shape_prim_expr)
            anchor = self.cfg.prim_path.rstrip("/")
            paths = [anchor + ("/" + path if path else "") for path in relative]
            # The anchor is Isaac Lab's env REGEX (2.3: env_.*, 3.0: env_[^/]+); the body suffix is exact.
            patterns = [_unitport_re.compile(anchor + (_unitport_re.escape("/" + path) if path else ""))
                        for path in relative]
            self._sensor_key = _UnitPortNewtonManager.add_contact_sensor(
                body_names_expr=paths,
                shape_names_expr=None,
                contact_partners_body_expr=self.cfg.filter_prim_paths_expr or None,
                contact_partners_shape_expr=self.cfg.filter_shape_prim_expr or None)
            self._create_buffers()
            if self._num_sensors != len(relative):
                raise RuntimeError("Newton contact selection differs from the verified USD body selection")
            # Newton orders sensors by model labels, not by requested patterns.
            # Verify each environment and preserve that order for reward indexing.
            labels = self._get_model_labels("body")
            _view = self.contact_view
            _idx = getattr(_view, "sensing_indices", None)
            selected = [labels[int(i)] for i in (_idx if _idx is not None else _view.sensing_obj_idx)]
            if len(selected) != self._num_envs * len(relative):
                raise RuntimeError("Newton contact selection has inconsistent environment counts")
            order = None
            seen_roots = set()
            for start in range(0, len(selected), len(relative)):
                group_order, roots = [], set()
                for label in selected[start:start + len(relative)]:
                    matches = [i for i, pat in enumerate(patterns) if pat.fullmatch(label)]
                    if len(matches) != 1:
                        raise RuntimeError("Newton contact label %s matches %d of the requested USD bodies "
                                           "under %s, expected exactly one" % (label, len(matches), anchor))
                    i = matches[0]
                    group_order.append(i)
                    roots.add(label[:-(len(relative[i]) + 1)] if relative[i] else label)
                if (set(group_order) != set(range(len(relative))) or len(roots) != 1
                        or roots & seen_roots or (order is not None and group_order != order)):
                    raise RuntimeError("Newton contact body ordering differs between environments")
                seen_roots.update(roots)
                order = group_order
            # Referencing a rigid defaultPrim at Robot changes its leaf name.
            # Retain the source body's verified name, including that root case.
            self._sensor_names = [names[i] for i in order]
            self._init_error = None
        except Exception as exc:
            self._init_error = "UnitPort contact sensor initialization failed: " + str(exc)
            raise RuntimeError(self._init_error) from exc


@configclass
class UnitPortContactSensorCfg(_UnitPortNewtonContactSensorCfg):
    class_type: type = UnitPortContactSensor
    body_paths: list[str] = []
    body_names: list[str] = []

    @property
    def sensor_body_prim_expr(self) -> str:
        # The pinned configclass checks properties in the concrete class's
        # __dict__, not its MRO. Declare the inherited read-only alias here
        # so copying configuration does not attempt to assign to it.
        return self.prim_path

'''
