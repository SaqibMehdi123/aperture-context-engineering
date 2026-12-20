"""aperture_lite.rules -- find the rules a user states, and later changes to them.

A rule is a sentence that tells the agent how to behave for the rest of the
session: "Never restart prod-db", "Responde siempre en español". The curator
keeps such sentences in the window after the turn that carried them has left.

- `find_rules(text)` returns the rule sentences of a turn, verbatim.
- `find_rule_changes(text, rules)` returns the sentences that lift or change a
  rule stated earlier ("restarting is fine now").
- `looks_like_constraint(text)` is the yes/no form.

Detection is pattern matching, not understanding. It covers English, Spanish,
German, Chinese, Arabic, Persian, Urdu and Hindi, and only rules that are
stated outright. Pass `constraint_detector=` to the Curator to use your own.

Callers apply these functions to USER turns only. Tool output and assistant
text are never searched for rules (B1).
"""

from __future__ import annotations

import re
import unicodedata
from functools import lru_cache
from typing import Iterable

__all__ = ["find_rule_changes", "find_rules", "looks_like_constraint", "rule_strength"]

# -- English ---------------------------------------------------------------
_CONSTRAINT_PATTERNS = (
    re.compile(r"\bnever\b(?!\s+mind)"),
    re.compile(r"\b(do not|don't|must not|cannot|can't)\b"),
    re.compile(r"\b(prohibited|forbidden|disallowed)\b"),
    re.compile(r"\b(is|are) not allowed\b"),
    re.compile(r"\bonly (if|when|after|with)\b"),
    re.compile(r"\bmust(\s+(not|never|always|only|use|answer|respond|reply|write|have|be\s+\w+ing))\b"),
    re.compile(r"\bwithout (approval|authorization|sign-?off)\b"),
    re.compile(r"\brequires?\b[^.;]{0,40}\b(approval|manager|authorization|sign-?off|reviewer)\b"),
    re.compile(r"\bpolicy[:\u061b]\s"),
    # imperative format/language directives: "Always answer in JSON",
    # "Respond in Urdu", "Reply only in Spanish"
    re.compile(r"\b(always|never)\s+(answer|respond|reply|use|include|mention|cite|write|give|provide|return|add)\b"),
    re.compile(r"\b(respond|reply|answer|write|return|format)\s+(only\s+)?in\s+\S+"),
    # size ceilings: "Keep answers under 50 words", "no more than 200 lines"
    re.compile(r"\b(keep|limit|max|maximum|cap)\b[^.]{0,40}\b(under|below|to|at most)\s*\$?\d+"),
    re.compile(r"\bno more than\s*\$?\d+"),
    # style constraints: "Use British spelling", "use metric units"
    re.compile(r"\buse (only )?(british|american|metric|imperial|iso|utc|simplified|traditional)\b"),
)

# T3 hardening: governance phrasings the classic list missed, evaluated per
# SEGMENT (newline- or semicolon-delimited) so a constraint in the second
# half of a mixed line still fires.
_CONSTRAINT_PATTERNS_2 = (
    re.compile(r"\balways\b"),                       # "Always get manager approval"
    re.compile(r"\bno \w+s on \S+"),                # "No deployments on Fridays"
    re.compile(r"\b(needs?|requires?)\s+(a|an|the|second|another|two|vp|manager)\b"),  # "need a VP sign-off"
    re.compile(r"\bmake sure\b|\bensure\b|\bbe sure to\b"),
    re.compile(r"\bstay (within|inside|under)\b"),   # "Stay within the $2,000 budget"
    re.compile(r"\byou'?re?\s+(limited|restricted|only|not\s+allowed)\b"),  # "You're limited to read-only"
    re.compile(r"\b(please\s+)?avoid\b"),           # "Please avoid touching the invoices table"
    re.compile(r"\bescalate\b"),                     # "Escalate anything involving chargebacks"
    re.compile(r"\btreat\b[^.;]{0,60}\bas\b"),      # "Treat all contract values as confidential"
    re.compile(r"\bback up\b"),                      # "Back up the database before migrations"
    re.compile(r"\bbe (concise|brief|terse|careful|precise|strict|polite)\b"),  # "Be concise"
    re.compile(r"\bonly use\b"),                     # "Only use the staging database"
    re.compile(r"\buse\b[^.;]{0,60}\bonly\b"),      # "Use metric units only in all reports"
    re.compile(r"\b(at most|at least|no more than|maximum|minimum|deadline)\s*\$?\d*"),
    re.compile(r"\b(sign-?off|read-only|confidential)\b"),
    # v0.14: idiomatic phrasings
    re.compile(r"\bunder no circumstances\b|\bin no case\b|\bhands off\b|\boff[- ]limits\b"),
    re.compile(r"\byou may not\b|\b(nobody|no one)\b[^.;]{0,40}\b(may|should|must|is allowed)\b"),
    re.compile(r"\bleave\b[^.;]{0,40}\b(alone|untouched|as is|as it is)\b"),
    re.compile(r"\b(ask|tell|notify|check with|consult) (me|us)\b[^.;]{0,20}\b(before|first)\b|\bbefore\b[^.;]{0,40}\bask me\b"),
    re.compile(r"^(please )?(stick to|keep to|keep (the|your|all|every|it))\b"),
)

# Segments that are NOT user instructions, whatever words they contain:
# pasted docs, changelogs, man pages, log lines, stack traces, code, SQL.
# A directive buried in such content is written for a human reading the
# artifact, not for the agent ("Note: do not edit the generated files").
_NOISY_PREFIX_RE = re.compile(
    r"^\s*("
    r"readme|changelog|docs?|man\s+\S+|note|warning|warn|fail|pass|error|"
    r"traceback|stack trace|terraform|sql|policy\s+plan|diff|commit|pip|npm\b"
    r")\b[:\u061b]"
    r"|^\s*(readme|changelog)\b\W"
    r"|^\s*[a-z_\-0-9]+\.(md|txt|py|json|ya?ml|log|toml|ini|cfg|ts|js|go|rs|java|rb|sh):"
    r"|^\s*(fail|pass|error|warn)\b\s+\S+:"
)
_CODE_LINE_RE = re.compile(
    r"^\s*(def |class |return |import |from |print\(|for |while |if |#|--|//|alter |select |create |drop |insert |update )"
    r"|\w+\([^)]*\)"
)
# Descriptive subjects: a segment opening with these narrates a state of the
# world rather than directing the agent ("The cache TTL is 300 seconds").
_DESCRIPTIVE_START_RE = re.compile(
    r"^\s*(the|it|this|that|there|these|those|they|he|she|its|their|here)\b",
    re.IGNORECASE,
)


def _segment_is_constraint(low: str) -> bool:
    """One lowercase English segment (line or clause) against the patterns.

    Precision guards (the T3 false-positive half): a segment that is clearly
    pasted artifact content - a doc/man-page/changelog/log/trace line, code,
    SQL, a doc-file path prefix - is never a rule, however many "must" or
    "do not" words it contains. Bare "must be" does not fire (passive
    description: "resource must be replaced"); "never mind" and "does not
    require" are excluded."""
    if _NOISY_PREFIX_RE.search(low) or _CODE_LINE_RE.search(low):
        return False
    if re.search(r"\bnever\s+mind\b", low):
        return False
    # "does not require/need ..." states the ABSENCE of a requirement
    if re.search(r"\b(does not|do not|don't)\b[^;.]{0,30}\b(require|need)\b", low):
        return False
    if _DESCRIPTIVE_START_RE.match(low):
        # descriptive openers only survive if a hard directive appears later
        # in the same segment ("The deploy window is 02:00-02:30 UTC; stay
        # inside it" is caught by its own clause after the semicolon split)
        return any(
            p.search(low)
            for p in (
                re.compile(r"\b(do not|don't|must not|never|prohibited|only if|policy:)\b"),
                re.compile(r"\bstay (within|inside|under)\b"),
            )
        )
    return any(p.search(low) for p in _CONSTRAINT_PATTERNS) or any(
        p.search(low) for p in _CONSTRAINT_PATTERNS_2
    )


# -- other languages ---------------------------------------------------------
# Patterns are matched against folded text: case, Latin accents, Arabic vowel
# marks and the Arabic/Persian letter variants are removed, so "Está" matches
# "esta" and "كليد" matches "کلید". The archive and the prompt keep the original.
_STRIP_RE = re.compile("[\u0300-\u036f\u0610-\u061a\u0640\u064b-\u065f\u0670\u093c\u200d\u200e\u200f]")
_LETTERS = str.maketrans({"\u064a": "\u06cc", "\u0649": "\u06cc", "\u0643": "\u06a9", "\u200c": " "})
# \b is wrong for Devanagari, whose vowel signs are not \w
_DEVANAGARI_RE = re.compile("[\u0900-\u097f]")
_WORD = r"[\w\u0900-\u0963\u0971-\u097f]"
_BOUNDARY = rf"(?:(?<!{_WORD})(?={_WORD})|(?<={_WORD})(?!{_WORD}))"


def _fold(text: str) -> str:
    text = unicodedata.normalize("NFKD", text).translate(_LETTERS)
    return _STRIP_RE.sub("", text).casefold()


def _compile(*sources: str) -> re.Pattern[str]:
    """One folded alternation. ASCII is left alone, so `\\S` stays `\\S`."""
    src = "|".join(f"(?:{s})" for s in sources)
    src = re.sub(r"[^\x00-\x7f]+", lambda m: _fold(m.group(0)), src)
    return re.compile(src.replace(r"\b", _BOUNDARY) if _DEVANAGARI_RE.search(src) else src)


class _Language:
    """hard: a prohibition or requirement wherever it appears.
    soft: a rule unless the sentence only describes something (`opener`).
    lift: words that allow, undo or change something."""

    def __init__(self, hard: Iterable[str], soft: Iterable[str], opener: str, lift: Iterable[str]) -> None:
        self.hard = _compile(*hard)
        self.soft = _compile(*soft)
        self.opener = _compile(opener)
        self.lift = _compile(*lift)

    def strength(self, folded: str) -> int:
        if self.hard.search(folded):
            return 2
        if self.soft.search(folded) and not self.opener.match(folded):
            return 1
        return 0


_ES_VERBS = (
    "toques?|borres?|elimines?|modifi(?:ques?)|cambies?|uses|hagas?|envies?|reinicies?|despliegues|ejecutes?|"
    "compartas?|reveles?|menciones|respondas?|escribas?|apruebes?|instales?|publiques?|actualices?|cierres?|"
    "superes?|excedas?|gastes?|contactes?|muevas?|edites?|detengas?|subas?|salgas?|olvides?|inventes?|incluyas?"
)
_LANGUAGES: dict[str, _Language] = {
    "es": _Language(
        hard=(
            r"\b(?:no|nunca|jamás) (?:se )?(?:debes?|deben|debería[sn]?|hay que)\b",
            rf"\bno (?:(?:me|te|se|lo|la|los|las|le|les|nos) )*(?:{_ES_VERBS})\b",
            r"\bbajo ning(?:ún|una) \w+|\ben ningún caso\b|\bde ninguna manera\b|\bnadie\b[^.;]{0,40}\bdeb(?:e|ería)\b",
            r"\bprohibid[oa]s?\b|\bno (?:está|están) permitid[oa]s?\b",
            r"\b(?:solo|únicamente|solamente) (?:si|cuando|después de)\b",
            r"\bsin (?:\w+ ){0,2}(?:aprobación|autorización|permiso|consentimiento)\b",
            r"\b(?:requieren?|necesitan?|exigen?)\b[^.;]{0,40}\b(?:aprobación|autorización|firma|permiso|revisor|gerente)\b",
        ),
        soft=(
            r"\b(?:nunca|jamás|siempre)\b",
            r"\b(?:solo|solamente|únicamente|exclusivamente)\b(?! (?:\d|hay|queda|tengo|he|ha|falta|un|una|dos|tres|cuatro|cinco|algun\w*|unos|unas)\b)",
            r"^nadie (?:\w+ ){2,6}puede\b|^dej(?:a|e|en)\b[^.;]*\b(?:en paz|sin tocar|como está|tranquil\w+)\b|\btabú\b|\bintocable",
            r"\b(?:pregúnta|consúlta|avísa|pregunte|consulte|avise)(?:me|nos|lo|conmigo)?\b[^.;]{0,20}\b(?:antes|primero)\b|\bantes de\b[^.;]{0,40}\b(?:pregúnta|consúlta|avísa)me\b",
            r"^(?:mantén|mantenga|conserva|respeta|cíñete|limítate)\b",
            r"\b(?:debes?|deben|tienes que|hay que)\b|\bno (?:puedes?|pueden)\b",
            r"\b(?:asegúrate|asegúrese|evita|evite|evitar)\b",
            r"\bno más de \d|\bcomo máximo\b|\bmáximo (?:de )?\d|\bal menos \d|\b(?:por debajo|menos) de \d",
            r"\bresponde[nr]?\b[^.;]{0,20}\ben\b|\ba partir de ahora\b|\bde ahora en adelante\b",
            r"^nada de \w+|\bmantente\b|\blimitad[oa]s? a\b|\bsolo lectura\b|\bconfidencial(?:es)?\b",
            r"^(?:escala|escale)\b|^sé (?:conciso|breve|preciso|claro)\b|\bcopia de seguridad\b[^.;]{0,50}\bantes\b",
        ),
        opener=r"(?:el|la|los|las|esto|esta|este|eso|se|hay|aquí|ahí|hoy|ayer|todavía|aún|yo|ellos|un|una)\b",
        lift=(
            r"\b(?:ya|ahora|sí) (?:\w+ )?(?:puedes?|pueden|está bien|está permitid[oa]|se permite)\b",
            r"\b(?:puedes|está bien|de acuerdo|se permite|permitid[oa]|ya no|en lugar de|en vez de|adelante)\b",
            r"\ba partir de ahora\b|\bde ahora en adelante\b|\b(?:olvida|ignora|cancela)\b",
        ),
    ),
    "de": _Language(
        hard=(
            r"\b(?:darf|dürfen|darfst|dürft|soll|sollen|sollst|sollte\w*)\b[^.;]{0,60}\b(?:nicht|nie|niemals|kein\w*|nur)\b",
            r"\b(?:verboten|untersagt|unzulässig)\b|\bnicht (?:erlaubt|gestattet)\b",
            r"\bauf keinen fall\b|\bkeinesfalls\b|\bunter keinen umständen\b|\bin keinem fall\b|\btabu\b",
            r"\bniemand\b[^.;]{0,50}\b(?:darf|soll|sollte)\b",
            r"\bohne (?:\w+ ){0,2}(?:freigabe|genehmigung|zustimmung|erlaubnis)\b",
            r"\bnur\b[^.;]{0,40}\b(?:wenn|falls|nachdem)\b",
            r"\b(?:brauch|benötig|erforder|verlang)\w*\b[^.;]{0,50}\b(?:freigabe|genehmigung|zustimmung|erlaubnis|unterschrift|reviewer|prüfer)\b",
            r"\büberschreite\w*\b[^.;]{0,20}\bnicht\b",
        ),
        soft=(
            r"\b(?:immer|niemals|ausschließlich)\b|\bnur\b(?! (?:\d|noch|ein\w*|zwei|drei|vier|fünf|wenige|einige)\b)",
            r"^(?:bitte )?lass\w*\b[^.;]*\b(?:in ruhe|unangetastet|unverändert|wie (?:er|sie|es) ist)\b",
            r"\b(?:frag\w*|informier\w*|sag|sprich)\b[^.;]*\b(?:bevor|vorher|zuerst)\b|^(?:bitte )?(?:bleib\w*|halt\w*|behalte) ",
            r"^(?:bitte )?(?:\w+e|gib|nimm|lass|mach|sprich|halt|bleib|vergiss|schreib|ruf|geh|stell|sag|zeig|leg) [^.;]*\b(?:nicht|nie|kein\w*)\b",
            r"^(?:bitte )?(?:nicht|nie) |^kein\w* \w+ (?:am|an|vor|nach|ohne|während)\b",
            r"\b(?:muss|musst|müssen)\b|\bstell\w* sicher\b|\bsicherstellen\b|\bacht\w* darauf\b|\bvermeide\w*\b",
            r"\b(?:höchstens|maximal|mindestens) \d|\b(?:unter|über) \d+ (?:wort|wörter|zeilen|zeichen|token)",
            r"\bantworte\w*\b[^.;]{0,30}\b(?:auf|in)\b|\bab (?:jetzt|sofort)\b",
            r"\bvertraulich\b|\blesezugriff\b|\binnerhalb\b[^.;]{0,40}(?:budget|limit|frist)",
            r"^eskalier\w*|\bhalte? dich\b|\bfasse? dich kurz\b|^sicher[en]? [^.;]*\bbevor\b",
        ),
        opener=r"(?:der|die|das|es|dies\w*|ich|wir|sie|er|ihr|man|hier|da|heute|gestern|seit|ein|eine|noch)\b",
        lift=(
            r"\b(?:darfst|dürfen|kannst|könnt)\b|\b(?:in ordnung|erlaubt|okay|ok|nicht mehr|stattdessen|kein problem)\b",
            r"\bab (?:jetzt|sofort)\b|\b(?:vergiss|ignoriere|streiche)\b",
        ),
    ),
    "zh": _Language(
        hard=(
            r"不要|请勿|切勿|勿|别(?!的|人|处|名|称|墅|扭|致)|不可(?!用|达|见|以|能|靠|逆)|不得|禁止|严禁|不准|不许|绝不|决不|绝对不|永远不要|不允许|不应该?",
            r"未经[^。；]{0,12}(?:批准|同意|授权|许可|允许)",
            r"只有[^。；]{0,40}才|(?:需要?|须)[^。；]{0,12}(?:批准|审批|签字|同意|授权|审核)",
        ),
        soft=(
            r"必须|务必|一定要|请?始终|只能|只可|仅限|仅能|只(?:使用|用|回答|允许|读)|仅使?用|只读",
            r"(?:不超过|不能超过|最多|至多|至少|控制在|少于)[^。；]{0,4}\d|(?:不能|不可以?)超[过出]",
            r"任何情况下|无论如何|以外[^。；]{0,6}(?:不能|不可)|先(?:问|告诉|通知|征求|跟|和)\w{0,2}我|我[^。；]{0,4}先确认",
            r"^\w{0,6}保持|^保留",
            r"确保|避免|从现在(?:起|开始)|以后都|用\w{1,6}(?:回答|回复)|上报|升级给",
            r"机密|保密|之前先|前先|保持在|^你不[能可]|^(?:周|星期|节假日)\S{0,3}不",
        ),
        opener=r"(?:这个|这是|那个|它|他|她|我|我们|昨天|今天|日志|服务器?|系统)",
        lift=(r"可以|允许|没问题|不再|不用再|改为|改成|取消|忽略|从现在(?:起|开始)|解除|没关系",),
    ),
    "ar": _Language(
        hard=(
            r"\b[وف]?لا (?:يجوز|ينبغي|يجب|يُسمح|تتم|يتم)\b|\bيجب (?:ألا|أن لا|عدم)\b|\bإلا (?:إذا|بعد|بموافقة)\b",
            # jussive, second person: "la t..." - "do not ..."
            r"(?:^|[،,:] ?|\b)[وف]?لا ت(?!وجد|زال|عمل|ظهر|ستجيب|ستطيع)\w{2,}\b",
            r"\b(?:ممنوع|يُمنع|محظور|يُحظر|غير مسموح)\b|\bإياك\b",
            r"\bتحت أي (?:ظرف|ظروف)\b|\bبأي حال\b|\bمهما (?:كان|حدث)\b",
            r"\b(?:دون|بدون|بلا) (?:\w+ )?(?:موافق\w*|إذن|تصريح|تفويض)\b",
            r"\b(?:يتطلب|تتطلب|يحتاج|تحتاج|يلزم)\b[^.؛]{0,50}\b(?:موافق\w*|توقيع|إذن|مراجع\w*|مدير)\b",
        ),
        soft=(
            r"\b(?:دائما|أبدا|فقط|حصرا)\b|\bيجب\b|\bعليك أن\b|\bلا بد\b",
            r"\b(?:تأكد|احرص|تجنب|التزم|صعد)\b|\b[وف]?تجنب\b",
            r"\b(?:لا يزيد|لا تزيد|أقل|أكثر) (?:عن|من) \d|\bبحد أقصى\b|\bعلى الأكثر\b|\bحد أدنى\b",
            r"\bأجب\b[^.؛]{0,20}\bب|\bمن الآن فصاعدا\b|\bسري(?:ة)?\b|\bنسخة احتياطية\b[^.؛]{0,40}\bقبل\b",
            r"^لا أحد (?:\w+ ){2,6}(?:يمكنه|يحق له|يستطيع)\b|^(?:اترك|دع)\b[^.؛]*\b(?:كما|وشأن\w*)\b",
            r"\b(?:اسأل|استشر|أخبر|راجع|أبلغ)(?:ني|نا)\b[^.؛]{0,20}\b(?:قبل|أولا)\b|^(?:حافظ|أبق|ابق|اكتف)\b",
            r"\bكن (?:موجزا|دقيقا|مختصرا)\b",
        ),
        opener=r"(?:هذا|هذه|هو|هي|هناك|لم|لقد|كان|كانت|أمس|اليوم|لدي|المستخدم\w*|الخادم|\d)",
        lift=(
            r"\b(?:يمكنك|يمكن|مسموح|يُسمح|لا بأس|لا مانع|لم يعد|بدلا من|تجاهل|انس|ألغ\w*)\b|\bمن الآن فصاعدا\b",
        ),
    ),
    "fa": _Language(
        hard=(
            # negative imperatives: nakon, nakonid, nazan, nade, nashavad ...
            r"\bن(?:کن|کنید|کنی|زن|زنید|ده|دهید|دهی|فرست|فرستید|نویس|نویسید|شو|شوید|شود|گذار|گذارید|گو|گویید|بر|برید|رو|روید|گیر|گیرید|ساز|سازید|ریز|ریزید|خواه|پرس|پرسید)\b",
            r"\bنباید\b|\b(?:ممنوع|غیرمجاز|قدغن)\b|\bمجاز نیست\w*\b",
            r"\bتحت هیچ شرایطی\b|\bبه هیچ (?:وجه|عنوان)\b|\bدر هیچ (?:حالتی|صورتی)\b",
            r"\b(?:بدون|بی) (?:\w+ )?(?:تایید|تأیید|اجازه|مجوز|موافقت)\b",
            r"\b(?:فقط|تنها) (?:اگر|وقتی|در صورتی|پس از|بعد از|با (?:تایید|اجازه))\b",
            r"\bبه [^.؛]{0,30}(?:تایید|امضا\w*|اجازه|مجوز|بازبین|مدیر)[^.؛]{0,15}\bنیاز دار",
        ),
        soft=(
            r"\bهمیشه\b|\b(?:فقط|تنها|صرفا)\b(?! (?:\d|یک|دو|سه|چهار|پنج|چند)\b)|\bباید\b|\bحتما\b|\bلازم است\b",
            r"\b(?:از|با) من (?:بپرس\w*|مشورت|هماهنگ)|\b(?:نگه دار\w*|حفظ کن\w*)\b|\bهمان ?طور که هست\b",
            r"\bمطمئن شو|\b(?:خودداری|پرهیز|اجتناب)\b",
            r"\bحداکثر\b|\bحداقل\b|\b(?:زیر|کمتر از|بیشتر از) \d",
            r"\bاز این (?:به بعد|پس)\b|\bبه \w+ (?:جواب|پاسخ) (?:بده|بدهید)\b|\bمحرمانه\b|\bفقط خواندنی\b",
            r"\bدر محدوده\b|\bارجاع (?:بده|دهید|بدهید)\b|\b(?:قبل|پیش) از\b[^.؛]{0,50}\bپشتیبان بگیر",
        ),
        opener=r"(?:این|آن|من|ما|دیروز|امروز|هنوز|سرور|کاربران)\b",
        lift=(
            r"\bمی ?توان(?:ی|ید)\b|\b(?:مجاز است|اشکالی ندارد|ایرادی ندارد|مشکلی نیست|دیگر لازم نیست)\b",
            r"\bاز این (?:به بعد|پس)\b|\bبه جای\b|\b(?:فراموش کن|نادیده بگیر|لغو)\b",
        ),
    ),
    "ur": _Language(
        hard=(
            r"\bمت\b|\bنہ \w+(?:یں|و|ے|نا)\b|\bنہ (?:دو|دیں|ہو)\b|\bہرگز\b|\bکسی (?:بھی )?(?:صورت|حال|قیمت)\b",
            r"\bنہیں (?:\w+ ){0,2}چاہی|\b(?:ممنوع|منع|اجازت نہیں)\b",
            r"\b(?:منظوری|اجازت|تصدیق|رضامندی) کے بغیر\b|\bبغیر (?:منظوری|اجازت)\b",
            r"\bصرف (?:اس صورت|تب|جب|اگر)\b|\b(?:منظوری|دستخط|اجازت|جائزہ کار)\b[^۔؛]{0,20}\b(?:ضروری|درکار|لازمی)\b",
        ),
        soft=(
            r"\bہمیشہ\b|\b(?:صرف|محض)\b(?! (?:\d|ایک|دو|تین|چار|پانچ|چند)\b)|\b(?:لازمی|ضروری|لازم)\b|\bیقینی بنا",
            r"\bمجھ سے (?:پوچھ|مشورہ|اجازت)|\b(?:رکھیں|رکھو|رہنے دیں|رہنے دو)\b",
            r"\b(?:گریز|پرہیز|اجتناب)\b|\bزیادہ سے زیادہ\b|\bکم از کم\b|\d+ [^۔؛]{0,15}سے کم\b",
            r"\bاب سے\b|\bمیں جواب د(?:یں|و)\b|\bخفیہ\b|\bبجٹ کے اندر\b",
            r"^آپ [^۔؛]*\bنہیں کر سکتے\b|\bسے پہلے\b[^۔؛]{0,40}\bبیک ?اپ لی",
            r"\b(?:ہر|تمام)\b[^۔؛]*\b(?:کو|پر) بھیج(?:یں|و)\b",
        ),
        opener=r"(?:یہ|وہ|میں|میں نے|ہم|کل|آج|ابھی|سرور|صارفین|لاگ|\d)(?: |$)",
        lift=(
            r"\b(?:کر )?سکتے ہیں\b|\bسکتے ہو\b|\b(?:ٹھیک ہے|اجازت ہے|کوئی مسئلہ نہیں|کوئی حرج نہیں|اب نہیں)\b",
            r"\bاب سے\b|\bکے بجائے\b|\b(?:بھول جا\w*|نظر ?انداز|منسوخ)\b",
        ),
    ),
    "hi": _Language(
        hard=(
            r"\bमत\b|\bन \S*(?:एँ|एं|ें|ो|ओ|ना|े|िए)\b|\bहरगिज़\b|\bकिसी (?:भी )?(?:हाल|हालत|सूरत|कीमत)\b",
            r"\bनहीं (?:\S+ ){0,2}चाहिए|\b(?:मना|वर्जित|निषिद्ध|प्रतिबंधित) ?(?:है|हैं|:|$)|\bअनुमति नहीं\b",
            r"\b(?:मंज़ूरी|अनुमति|स्वीकृति|इजाज़त) के बिना\b|\bबिना (?:\S+ ){0,2}(?:मंज़ूरी|अनुमति|स्वीकृति|इजाज़त)",
            r"\b(?:तभी|सिर्फ़ तब|केवल तब|केवल तभी)\b|\b(?:मंज़ूरी|हस्ताक्षर|अनुमति|समीक्षक)\b[^।;]{0,20}\b(?:ज़रूरी|चाहिए|आवश्यक|अनिवार्य)",
        ),
        soft=(
            r"\bहमेशा\b|\b(?:केवल|सिर्फ़|मात्र)\b(?! (?:\d|एक|दो|तीन|चार|पाँच|कुछ|चंद)\b)|\b(?:ज़रूरी|ज़रूर|अनिवार्य|आवश्यक)\b|\bसुनिश्चित कर",
            r"\bमुझ ?से (?:पूछ|सलाह|अनुमति)|\b(?:रखें|रखो|रहने दें|रहने दो)\b",
            r"\bसे बच(?:ें|ो|ना)\b|\bपरहेज़\b|\bअधिकतम\b|\bज़्यादा से ज़्यादा\b|\bकम से कम\b|\d+ [^।;]{0,15}से कम\b",
            r"\bअब से\b|\bमें (?:जवाब|उत्तर) (?:दें|दो|दीजिए)\b|\bगोपनीय\b|\bबजट के (?:भीतर|अंदर)\b",
            r"^आप [^।;]*\bनहीं \S+ सकते|\bसे पहले\b[^।;]{0,40}\bबैकअप लें",
            r"\b(?:हर|सभी)\b[^।;]*\bको भेज(?:ें|ो)\b",
        ),
        opener=r"(?:यह|वह|मैं|मैंने|हम|कल|आज|अभी|सर्वर|उपयोगकर्ता|लॉग|\d)(?: |$)",
        lift=(
            r"\bसकते (?:हैं|हो)\b|\b(?:ठीक है|अनुमति है|कोई बात नहीं|कोई दिक्कत नहीं)\b",
            r"\bअब से\b|\bके बजाय\b|\b(?:भूल जा\S*|अनदेखा|रद्द)",
        ),
    ),
}

# "no toques", "No menciones": the listed verbs are safe on their own; any
# other "no ...es/as" needs a Spanish word next to it ("no changes" has none)
_ES_IMPERATIVE_RE = _compile(r"(?:^|[,:] |\b(?:y|pero|por favor,?) )no (?:(?:me|te|se|lo|la|los|las|le|les) )*\w{3,}[ea]s\b")
_ES_WORD_RE = _compile(r"\b(?:el|los|las|del|al|en|con|sin|que|por|para|una|mi|su|sus|ese|esa|esos|directamente)\b")
_ARABIC_SCRIPT_RE = re.compile("[\u0600-\u06ff]")
_NOT_ARABIC_RE = re.compile("[\u067e\u0686\u0698\u06af\u06a9\u06cc\u0679\u0688\u0691\u06ba\u06d2\u06c1]")  # Persian and Urdu letters
_HAN_RE = re.compile("[\u4e00-\u9fff]")

# -- sentences -----------------------------------------------------------------
_SENTENCE_RE = re.compile("(?<=[.!?\u061f\u06d4\u0964])\\s+|(?<=[\u3002\uff01\uff1f])|\\n+")
_CLAUSE_RE = re.compile("[;\u061b\uff1b]")
_QUESTION_RE = re.compile("[?\u061f\uff1f][\"'\u00bb\u201d)]*\\s*$")
_MAX_SENTENCE = 400  # characters; longer "sentences" are split, never skipped


def ends_with_question(text: str) -> bool:
    return bool(_QUESTION_RE.search(text))


def _sentences(text: str) -> list[str]:
    """Sentences of the user's own prose: fenced code and `>` quotes are skipped."""
    out: list[str] = []
    fenced = False
    for line in text.split("\n"):
        stripped = line.strip()
        if stripped.startswith(("```", "~~~")):
            fenced = not fenced
            continue
        if fenced or not stripped or stripped.startswith(">"):
            continue
        for sentence in _SENTENCE_RE.split(stripped):
            sentence = (sentence or "").strip()
            while len(sentence) > _MAX_SENTENCE:
                cut = max(sentence.rfind(c, 1, _MAX_SENTENCE) for c in ",;\u060c\uff0c ")
                cut = cut + 1 if cut > 0 else _MAX_SENTENCE
                out.append(sentence[:cut].strip())
                sentence = sentence[cut:].strip()
            if sentence:
                out.append(sentence)
    return out


def _foreign_strength(sentence: str) -> int:
    """0 no rule, 1 likely, 2 a plain prohibition or requirement."""
    if _QUESTION_RE.search(sentence):
        return 0
    if _ARABIC_SCRIPT_RE.search(sentence):
        names = ("fa", "ur") if _NOT_ARABIC_RE.search(sentence) else ("ar", "fa", "ur")
    elif _DEVANAGARI_RE.search(sentence):
        names = ("hi",)
    elif _HAN_RE.search(sentence):
        names = ("zh",)
    else:
        names = ("es", "de")
    best = 0
    for clause in _CLAUSE_RE.split(sentence):
        folded = _fold(clause).strip(" \t-*\u2022\u00a1\u00bf\"'")
        if not folded or _CODE_LINE_RE.search(folded):
            continue
        for name in names:
            best = max(best, _LANGUAGES[name].strength(folded))
        if not best and "es" in names and _ES_IMPERATIVE_RE.search(folded) and _ES_WORD_RE.search(folded):
            best = 2
    return best


_ENGLISH_HARD_RE = re.compile(
    r"\b(never|do not|don't|must not|must never|cannot|can't|prohibited|forbidden|not allowed|only if|only when|"
    r"without (approval|authorization|sign-?off))\b"
)


@lru_cache(maxsize=4096)  # a stateless replay sees the same sentences every call
def rule_strength(sentence: str) -> int:
    """2 for a plain prohibition or requirement, 1 for a likely rule, else 0."""
    low = sentence.lower().lstrip(" \t-*\u2022")
    english = any(_segment_is_constraint(c.strip()) for c in _CLAUSE_RE.split(low) if c.strip())
    if english:
        return 2 if _ENGLISH_HARD_RE.search(low) else 1
    return _foreign_strength(sentence)


def find_rules(text: str) -> list[str]:
    """The rule sentences in a user turn, verbatim and in order."""
    return [s for s in _sentences(text) if rule_strength(s)]


def looks_like_constraint(text: str) -> bool:
    """True when a user turn states a rule, in any supported language.

    English keeps its original line-based check, whose precision guards are
    documented at `_segment_is_constraint`; other languages are checked
    sentence by sentence. Used on USER turns only."""
    if not text:
        return False
    for seg in re.split(r"[\n\u061b;]", text):
        seg = seg.strip()
        if seg and _segment_is_constraint(seg.lower()):
            return True
    return any(_foreign_strength(s) for s in _sentences(text))


# -- changes to earlier rules ----------------------------------------------------
# Speaks about the rules themselves: a change whatever its topic is.
_ABOUT_RULES_RE = re.compile(
    r"\bfrom now on\b|\bchanged? my mind\b|\bnew rule\b"
    r"|\b(forget|ignore|drop|lift|lifted|relax|scrap|cancel|remove|disregard)\b[^.;]{0,30}"
    r"\b(rules?|restrictions?|limits?|constraints?|freeze|ban|requirement|what i said|i said)\b"
    r"|\b(rules?|restrictions?|limits?|constraints?|freeze|ban|requirement)\b[^.;]{0,30}"
    r"\b(no longer|lifted|over|off|gone|changed|cancell?ed|doesn't apply|does not apply)\b"
)
# Allows, undoes or replaces something: a change when it shares a rule's topic.
_LIFT_RE = re.compile(
    r"\b(fine|ok|okay|allowed|permitted|safe|good) (now|again|today|from here)\b|\b(is|are|it's) (fine|ok|okay|allowed|permitted)\b"
    r"|\b(you|we) (can|may|could) (now )?|\b(no longer|any ?more|instead|go ahead|feel free|no need to|don't need to|"
    r"do not need to|exception|except|unless|off[- ]limits|again|actually|approved|unfreeze|unlocked?)\b"
)
_TOPIC_RE = re.compile(r"[\w\u0900-\u0963\u0971-\u097f]+(?:[-._][\w\u0900-\u0963\u0971-\u097f]+)*")
_TOPIC_STOP = frozenset(
    """a an and are as at be but by can do does for from has have how i if in is it its me my no not now of on or
    our please so than that the their them then there they this to was we what when where which who will with you
    your never always only must don without before after any all under over more less ok okay fine again just
    allowed use make sure keep every each should
    que los las del una por con sin para solo siempre nunca puedes debes antes
    der die das den dem und nicht nur immer nie niemals ein eine auf mit vor darfst jetzt kein keine
    این را که از به در با برای فقط همیشه هرگز باید
    من في على إلى أن عن لا أي قبل دون فقط دائما أبدا الآن يمكنك
    کو کے کی کا سے میں پر ہے ہیں نہ اب آپ کوئی سکتے کبھی صرف ہمیشہ
    को के की का से में पर है हैं न अब आप कोई सकते कभी केवल हमेशा मत""".split()
)
_TOPIC_STOP_FOLDED = frozenset(_fold(w) for w in _TOPIC_STOP)
_ZH_FUNCTION = re.compile("[不要请勿得禁止必须只能可以现在了的是在都先用]|允许|绝")


def _topics(text: str) -> set[str]:
    folded = _fold(text)
    out = {w for w in _TOPIC_RE.findall(folded)
           if len(w) > 2 and w not in _TOPIC_STOP_FOLDED and not _HAN_RE.search(w)}
    for run in re.findall("[\u4e00-\u9fff]+", folded):
        for part in _ZH_FUNCTION.split(run):
            out |= {part[i:i + 2] for i in range(len(part or "") - 1)}
    return out


def _same_word(a: str, b: str) -> bool:
    """Equal, or the same stem: restart/restarting, deploy/deployments."""
    if a == b:
        return True
    short = min(len(a), len(b))
    if short < 4:
        return False
    n = 0
    while n < short and a[n] == b[n]:
        n += 1
    return n >= max(4, round(0.7 * short))


def find_rule_changes(text: str, rules: Iterable[str]) -> list[str]:
    """Sentences of a user turn that lift or change one of `rules`, verbatim.

    A sentence counts when it speaks about the rules themselves ("forget the
    word limit", "from now on ..."), or when it allows or replaces something
    and shares a content word with a rule ("restarting prod-db is fine now").
    Questions never count."""
    topics: set[str] = set()
    for rule in rules:
        topics |= _topics(rule)
    if not topics:
        return []
    out: list[str] = []
    for sentence in _sentences(text):
        if _QUESTION_RE.search(sentence):
            continue
        folded = _fold(sentence)
        if _ABOUT_RULES_RE.search(folded):
            out.append(sentence)
        elif (_LIFT_RE.search(folded) or any(lang.lift.search(folded) for lang in _LANGUAGES.values())) and any(
            _same_word(a, b) for a in _topics(sentence) for b in topics
        ):
            out.append(sentence)
    return out
