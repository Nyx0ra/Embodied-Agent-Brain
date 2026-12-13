"""S16 discrete endpoint checks in assumed metric world coordinates."""
from dataclasses import dataclass
from math import hypot,isfinite
from numbers import Real
import re

EPSILON=1e-9


@dataclass(frozen=True)
class PlanGeometryCheck:
    valid: bool
    actual_standoff: float | None
    target_id: int | None
    support_id: int | None
    violations: tuple[str, ...]
    schema_version: str = 'plan-geometry.v1'

    def __post_init__(self):
        if type(self.valid) is not bool or self.schema_version!='plan-geometry.v1':raise ValueError('invalid plan-geometry.v1 result')
        if self.actual_standoff is not None and (type(self.actual_standoff) is not float or not isfinite(self.actual_standoff)):
            raise ValueError('actual_standoff must be a finite measured float or None')
        if any(value is not None and (type(value) is not int or value<0) for value in (self.target_id,self.support_id)):
            raise ValueError('result IDs must be nonnegative original integers or None')
        if type(self.violations) is not tuple or any(type(value) is not str or not value.strip() for value in self.violations):
            raise ValueError('violations must be immutable nonblank strings')
        if self.valid and (self.actual_standoff is None or self.target_id is None or self.support_id is None or self.violations):
            raise ValueError('valid requires measured geometry, bound IDs and no violations')
        if not self.valid and not self.violations:raise ValueError('invalid requires explicit violations')


def _number(value,name,*,positive=False,nonnegative=False):
    if isinstance(value,bool) or not isinstance(value,Real):raise ValueError(f'{name} must be an original real number, not bool/string')
    try:result=float(value)
    except (OverflowError,TypeError,ValueError) as exc:raise ValueError(f'{name} is outside finite numeric range') from exc
    if not isfinite(result) or (positive and result<=0) or (nonnegative and result<0):
        raise ValueError(f'{name} must be finite'+(' and positive' if positive else ' and nonnegative' if nonnegative else ''))
    return result


def _id(value,name):
    if type(value) is not int or value<0:raise ValueError(f'{name} must be a nonnegative original int, not bool')
    return value


def _display_id(identifier):
    """Bound diagnostic text without restricting or altering the original ID.

    2048 bits need at most 617 decimal digits, below Python's minimum
    configurable conversion limit (640); larger integers never expand.
    """
    bits=identifier.bit_length()
    return str(identifier) if bits<=2048 else f'<large int ({bits} bits)>'


def _vector(value,name,*,positive=False):
    if type(value) not in (list,tuple) or len(value)!=3:raise ValueError(f'{name} must have exactly three real values')
    return tuple(_number(v,f'{name}[{i}]',positive=positive) for i,v in enumerate(value))


@dataclass(frozen=True)
class _Object:
    identifier: int
    tag: str
    low: tuple[float,float,float]
    high: tuple[float,float,float]

    @property
    def is_support(self):
        return re.search(r'\b(?:table|desk)\b',self.tag.replace('_',' '),flags=re.IGNORECASE) is not None


def _scene(scene):
    if type(scene) is not dict:raise ValueError('scene must be a dict')
    if 'world_frame_id' in scene and (type(scene['world_frame_id']) is not str or scene['world_frame_id']!='world'):
        raise ValueError('explicit world_frame_id must be world')
    bounds=scene.get('room_bounds')
    keys=('x_min','x_max','y_min','y_max')
    if type(bounds) is not dict or not set(keys).issubset(bounds):raise ValueError('room_bounds requires x_min/x_max/y_min/y_max')
    room=tuple(_number(bounds[k],f'room_bounds.{k}') for k in keys)
    if not room[0]<room[1] or not room[2]<room[3]:raise ValueError('room_bounds must have strictly ordered finite XY limits')
    objects=scene.get('objects')
    if type(objects) is not list:raise ValueError('scene.objects must be a list')
    checked={}
    for i,obj in enumerate(objects):
        if type(obj) is not dict:raise ValueError(f'objects[{i}] must be a dict')
        identifier=_id(obj.get('id'),f'objects[{i}].id')
        if identifier in checked:raise ValueError(f'duplicate object ID {_display_id(identifier)}')
        tag=obj.get('object_tag')
        if type(tag) is not str or not tag.strip():raise ValueError(f'objects[{i}].object_tag must be nonblank')
        center=_vector(obj.get('bbox_center'),f'objects[{i}].bbox_center')
        extent=_vector(obj.get('bbox_extent'),f'objects[{i}].bbox_extent',positive=True)
        low=tuple(c-e/2 for c,e in zip(center,extent));high=tuple(c+e/2 for c,e in zip(center,extent))
        if not all(isfinite(v) for v in low+high):raise ValueError(f'objects[{i}] derived AABB edges overflow finite range')
        if any(lo>=hi for lo,hi in zip(low,high)):raise ValueError(f'objects[{i}] positive size is not representable at its center')
        checked[identifier]=_Object(identifier,tag,low,high)
    return checked,room


def _actions(actions):
    if type(actions) is not list or not actions:raise ValueError('actions must be a nonempty list')
    allowed={'move_to':{'x','y','z','yaw','pos_tol'},'wait':{'duration'},'approach_and_lock':{'target_id','distance','posture'}}
    moves=[];approaches=[]
    for i,action in enumerate(actions):
        if type(action) is not dict or set(action)!={'action_type','params'}:raise ValueError(f'actions[{i}] must contain exactly action_type and params')
        kind=action['action_type'];params=action['params']
        if type(kind) is not str or kind not in allowed:raise ValueError(f'actions[{i}] unsupported action_type')
        if type(params) is not dict or not set(params).issubset(allowed[kind]):raise ValueError(f'actions[{i}] malformed or unknown parameters')
        if kind=='move_to':
            if not {'x','y'}.issubset(params):raise ValueError(f'actions[{i}] move_to requires x/y')
            x=_number(params['x'],f'actions[{i}].x');y=_number(params['y'],f'actions[{i}].y')
            for key in ('z','yaw'):
                if key in params:_number(params[key],f'actions[{i}].{key}')
            if 'pos_tol' in params:_number(params['pos_tol'],f'actions[{i}].pos_tol',positive=True)
            moves.append((i,x,y))
        elif kind=='wait':
            if 'duration' not in params:raise ValueError(f'actions[{i}] wait requires duration')
            _number(params['duration'],f'actions[{i}].duration',nonnegative=True)
        else:
            if 'target_id' not in params:raise ValueError(f'actions[{i}] approach requires target_id')
            target=_id(params['target_id'],f'actions[{i}].target_id')
            if 'distance' in params:_number(params['distance'],f'actions[{i}].distance',nonnegative=True)
            if 'posture' in params and (type(params['posture']) is not str or params['posture']!='BalanceStand'):
                raise ValueError(f'actions[{i}].posture may only be BalanceStand')
            approaches.append((i,target))
    if len(approaches)!=1 or approaches[0][0]!=len(actions)-1:raise ValueError('approach_and_lock must be the unique final action')
    if not moves:raise ValueError('at least one move_to before approach is required')
    return moves,approaches[0][1]


def _signed_xy_distance(x,y,low,high):
    dx=max(low[0]-x,0.,x-high[0]);dy=max(low[1]-y,0.,y-high[1])
    if dx or dy:return hypot(dx,dy)
    face=min(x-low[0],high[0]-x,y-low[1],high[1]-y)
    return -face if face else 0.


def _support_xy_matches(target, support, ratio, tolerance):
    # Require genuine positive overlap even when positional tolerance is enabled.
    if any(min(target.high[i], support.high[i]) <= max(target.low[i], support.low[i]) for i in (0, 1)):
        return False
    if ratio == 1.0:
        # Keep the legacy absolute containment epsilon at the default policy.
        return all(target.low[i] >= support.low[i] - tolerance - EPSILON and
                   target.high[i] <= support.high[i] + tolerance + EPSILON for i in (0, 1))
    fractions = [max(0., min(target.high[i], support.high[i] + tolerance) -
                     max(target.low[i], support.low[i] - tolerance)) /
                 (target.high[i] - target.low[i]) for i in (0, 1)]
    return fractions[0] * fractions[1] + EPSILON >= ratio


def validate_plan_geometry(scene:dict,actions:list[dict],*,required_standoff:float=.70,
                           min_support_ratio:float=1.0, support_xy_tolerance:float=0.,
                           support_height_tolerance:float=.10)->PlanGeometryCheck:
    """Check every discrete XY endpoint and the last move's true support gap.

    Ordinary malformed/unsupported input returns an invalid immutable report.
    World coordinates, complete objects and metric units are caller assumptions;
    this does not check swept paths, body radius, calibration or execution.
    Support is only a geometric proxy for choosing a navigation standoff AABB,
    NOT a physical stability, graspability or in-container verifier. The default
    remains full XY containment and 0.10m bottom/top tolerance. An explicit
    min_support_ratio in (0,1] uses target-footprint area coverage; XY tolerance
    expands the support AABB but never admits zero actual overlap. Tolerances
    are limited to [0,0.10]m (the legacy maximum vertical slack); this bound is a
    conservative configuration limit, not a physical-stability theorem.
    """
    try:
        required=_number(required_standoff,'required_standoff',positive=True)
        ratio=_number(min_support_ratio,'min_support_ratio',positive=True)
        xy_tol=_number(support_xy_tolerance,'support_xy_tolerance',nonnegative=True)
        height_tol=_number(support_height_tolerance,'support_height_tolerance',nonnegative=True)
        if ratio>1 or xy_tol>.10 or height_tol>.10:
            raise ValueError('support ratio must be in (0,1]; XY/height tolerances in [0,0.10] metres')
        objects,room=_scene(scene)
        moves,target_id=_actions(actions)
    except ValueError as exc:
        return PlanGeometryCheck(False,None,None,None,(str(exc),))
    target=objects.get(target_id)
    if target is None:return PlanGeometryCheck(False,None,None,None,(f'unknown approach target ID {_display_id(target_id)}',))
    if target.is_support:support=target
    else:
        supports=[]
        for obj in objects.values():
            if not obj.is_support:continue
            vertical=target.low[2]-obj.high[2]
            if not isfinite(vertical):return PlanGeometryCheck(False,None,target_id,None,('target/support height arithmetic overflow',))
            if (_support_xy_matches(target,obj,ratio,xy_tol)
                    and abs(vertical)<=height_tol+EPSILON):supports.append(obj)
        if len(supports)!=1:
            shown_ids=', '.join(_display_id(identifier) for identifier in sorted(o.identifier for o in supports))
            reason='no supporting table/desk matches XY support policy and bottom/top geometry' if not supports else f'ambiguous supporting tables/desks: [{shown_ids}]'
            return PlanGeometryCheck(False,None,target_id,None,(reason,))
        support=supports[0]
    _,last_x,last_y=moves[-1]
    actual=_signed_xy_distance(last_x,last_y,support.low,support.high)
    if not isfinite(actual):return PlanGeometryCheck(False,None,target_id,support.identifier,('actual support distance overflow',))
    violations=[]
    for index,x,y in moves:
        if not (room[0]-EPSILON<=x<=room[1]+EPSILON and room[2]-EPSILON<=y<=room[3]+EPSILON):
            violations.append(f'move_to at action[{index}] endpoint outside room_bounds')
        for obj in objects.values():
            if obj.low[0]-EPSILON<=x<=obj.high[0]+EPSILON and obj.low[1]-EPSILON<=y<=obj.high[1]+EPSILON:
                violations.append(f'move_to at action[{index}] endpoint inside/on object {_display_id(obj.identifier)} XY projection')
    if actual+EPSILON<required:violations.append(f'final move_to actual standoff {actual!r} below required {required!r}')
    return PlanGeometryCheck(not violations,float(actual),target_id,support.identifier,tuple(violations))


__all__=['PlanGeometryCheck','validate_plan_geometry']
