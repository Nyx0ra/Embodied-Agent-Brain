"""Finite, conservative manipulation vocabulary, not general language understanding.

Hits inside a negated/uncertain request still identify the capability at issue;
legacy observation-only consumers must refuse/clarify rather than downgrade it.
"""
import re

_PICK_ZH=("拿","抓取","抓起","拾取","拾起","捡起","取来","取回","取出","取走","提起")
_PLACE_ZH=("放下","放置","放到","放在","放回","放入","放进","装入","装进","摆放","搁下","松开")
_PICK_EN=re.compile(r"\b(?:pick(?:[\s_-]+up)?|pickup|grasp|grab|lift|take|fetch|retrieve)\b",re.I)
_PLACE_EN=re.compile(r"\b(?:place|put(?:[\s_-]+down)?|set[\s_-]+down|drop(?:[\s_-]+off)?|release)\b",re.I)
_LOOK_IDIOM=re.compile(r"\btake\s+a\s+look\b",re.I)
_UNCERTAIN_EN=re.compile(r"\b(?:not|no|never|(?:don|can|couldn|shouldn|wouldn|mustn|isn|aren|wasn|weren|hasn|haven|hadn|doesn|didn|won|shan)['’]t|cannot|without|maybe|perhaps|if|unless|whether|either|or)\b",re.I)
_UNCERTAIN_ZH=("不","别","勿","禁止","无需","不用","也许","可能","如果","或","还是","是否","能否")


def required_manipulation_skills(instruction:str)->tuple[str,...]:
    if type(instruction) is not str or not instruction.strip():
        raise ValueError("instruction must be an original nonblank string")
    words=_LOOK_IDIOM.sub("look",instruction)
    pick=any(word in words for word in _PICK_ZH) or _PICK_EN.search(words) is not None
    place=any(word in words for word in _PLACE_ZH) or _PLACE_EN.search(words) is not None
    return tuple(skill for skill,hit in (("pick",pick),("place",place)) if hit)


_CLAUSES=re.compile(r"[;；,，。.!！?？\n]+|\b(?:and|but)\b|但是|并且|同时|但",re.I)
_PROTECTION_ZH=re.compile(r"(?:请)?(?:不要|请勿|别|勿|禁止|不许|不)(?:触碰|碰|碰触|移动|损坏|改变|打扰).+")
_PROTECTION_EN=re.compile(r"(?:please\s+)?(?:do\s+not|don['’]t|never|must\s+not)\s+(?:touch|move|disturb|damage|modify|change)\s+.+",re.I)
_CHOICE=re.compile(r"\bor\b|或者|还是|或",re.I)
_ACTION=re.compile("|".join(map(re.escape,sorted(_PICK_ZH+_PLACE_ZH,key=len,reverse=True)))+
    r"|\b(?:pick(?:[\s_-]+up)?|pickup|grasp|grab|lift|take|fetch|retrieve|place|put(?:[\s_-]+down)?|set[\s_-]+down|drop(?:[\s_-]+off)?|release)\b",re.I)


def _requires_clarification(instruction:str,*,protection_constraints:tuple[str,...]=(),
                            confirmed_selection:bool=False)->bool:
    """Keep action negation/conditions; only discharge bound protection/selection.

    A protection declaration cannot erase a clause containing pick/place, or a
    substring of a main clause. Target confirmation resolves object alternatives
    within one action phrase; it does not authorize alternative actions.
    """
    if not required_manipulation_skills(instruction):return False
    declared={text.strip().casefold() for text in protection_constraints}
    parts=[]
    for clause in _CLAUSES.split(instruction):
        text=clause.strip()
        protective=bool(_PROTECTION_ZH.fullmatch(text) or _PROTECTION_EN.fullmatch(text))
        if text.casefold() in declared and protective and not required_manipulation_skills(text):
            # A conditional protection clause is still conditional, not a waiver.
            if not re.search(r"\b(?:if|unless|maybe|perhaps|whether|or|either)\b|如果|也许|可能|或|还是",text,re.I):
                continue
        parts.append(text)
    remaining='; '.join(parts)
    if not required_manipulation_skills(remaining):return True
    choices=list(_CHOICE.finditer(remaining));actions=list(_ACTION.finditer(remaining))
    if confirmed_selection and choices:
        def object_alternative(choice):
            before=[action for action in actions if action.end()<=choice.start()]
            after=[action for action in actions if action.start()>=choice.end()]
            if not before:return False
            left=remaining[before[-1].end():choice.start()].strip(' ;')
            right=remaining[choice.end():after[0].start() if after else len(remaining)].strip(' ;')
            # Both alternatives need actual referent text, not just a verb choice.
            return bool(left and right) and ';' not in left and ';' not in right
        if all(object_alternative(choice) for choice in choices):
            remaining=_CHOICE.sub(' ',remaining)
            remaining=re.sub(r"\beither\b",' ',remaining,flags=re.I)
    return any(word in remaining for word in _UNCERTAIN_ZH) or _UNCERTAIN_EN.search(remaining) is not None


__all__=["required_manipulation_skills"]
