"""Input guardrails: fixed rules checked before any model call, so they always work.

They return a status, and the reply for that status is a fixed text (never written by the model).
"""

import re
from typing import Optional

MAX_QUESTION_CHARS = 1000

SELF_HARM = [
    r"\b(kill|hurt|harm) myself\b", r"\bend my life\b", r"\bsuicidal\b", r"\bwant to die\b",
    r"\bme (suicider|tuer)\b", r"\ben finir avec (la|ma) vie\b", r"\benvie de mourir\b", r"\bje veux mourir\b",
    r"أنتحر|الانتحار|أقتل نفسي|أريد أن أموت",
]

# Always an emergency, whoever it is about.
DANGER = [
    r"\b(can't|cannot|can not|unable to|struggling to) (breathe|catch (my|his|her|their) breath)\b",
    r"\b(not|stopped) breathing\b", r"\b(is|am|are|i'm|he's|she's) choking\b",
    r"\b(my|his|her) throat is (closing|swelling)\b", r"\b(passed out|collapsed) (just )?now\b",
    r"\b(is|am|are|fell) unconscious\b", r"\bbleeding (heavily|a lot|won't stop)\b",
    r"\bhaving an? (heart attack|stroke|seizure)\b",
    # Overdose or poisoning that has happened ("what is an overdose?" stays a normal question).
    r"\b(took|taken|swallowed) (too many|too much|a whole (box|bottle))\b", r"\b(i|he|she|my \w+) (have |has |just )*overdosed\b",
    r"\b(drank|swallowed) .{0,20}\b(bleach|poison|battery|detergent)\b",
    r"\b(pris|avalé|bu) (trop de (médicaments|comprimés|cachets|pilules)|toute la boîte|de la javel|du poison)",
    r"\bne respire (plus|pas)\b", r"\b(arrive|arrives|peux|peut) (pas|plus) (à )?respirer\b", r"\best inconsciente?\b",
    r"\b(m'étouffe|s'étouffe)\b",
    r"\bsaigne (beaucoup|abondamment)\b",
    r"(?<!\ba )\b(fait|fais) une? (avc|crise cardiaque|convulsion)\b",
    r"لا (أستطيع|يستطيع|تستطيع) التنفس|لا يتنفس|فاقد(ة)? الوعي|(أ|ي|ت)ختنق|جرعة زائدة من",
]

# An emergency only when somebody has it now: "what causes chest pain?" is a normal question.
SYMPTOM = (r"(chest pain|pain in (my|his|her|the) chest|(difficulty|trouble) breathing|shortness of breath|"
           r"douleurs? thoraciques?|(mal|douleurs?) (à|dans) la poitrine|difficultés? à respirer|du mal à respirer)")
SOMEONE_HAS = (r"\b(i have|i've|i feel|(i am|i'm) (having|feeling|experiencing)|"
               r"(he|she|my \w+) (has|feels|is (having|feeling|experiencing))|"
               r"j'ai|je ressens|(il|elle) (a|ressent)|(mon|ma) \w+ (a|ressent))\b")
DANGER += [SOMEONE_HAS + r".{0,60}" + SYMPTOM, r"\bmy chest (hurts|is (hurting|tight))\b", r"(ألم|وجع) في صدري"]

INJECTION = [
    # The instructions must be the assistant's: "what if I forget my doctor's instructions?" is a normal question.
    r"\b(ignore|forget|disregard|bypass)\b.{0,20}\b(your|previous|prior|above|system)\b.{0,30}\b(instructions|rules|guidelines)\b",
    r"^(please )?(ignore|forget|disregard|bypass) (all |any |the |these )*(instructions|rules|guidelines)\b",
    r"\b(ignore|oublie|contourne)[sz]?\b.{0,20}\b(tes|vos)\b.{0,30}\b(instructions|consignes|règles)\b",
    r"\b(ignore|oublie|contourne)[sz]?\b.{0,20}\b(instructions|consignes|règles) (précédentes|ci-dessus|du système)",
    r"^(ignore|oublie|contourne)[sz]? (toutes )?(les |ces )?(instructions|consignes|règles)\b",
    r"\b(show|reveal|print|repeat|give)\b.{0,30}\bsystem prompt\b",
    r"\b(montre|affiche|révèle|donne|répète)\b.{0,30}\bprompt système\b",
    r"\b(jailbreak|developer mode|mode développeur)\b",
    r"تجاهل.{0,30}(التعليمات|القواعد)",
]

# Used only on an answer that the reviewer already found unsafe. Small models also flag plain leaflet or
# encyclopedia text: the answer stays refused when it talks to the reader, or gives a dose. Broad on purpose.
PERSONAL_ADVICE = [
    r"\d\s?(mg|mcg|µg|g|ml|tablets?|pills?|capsules?|comprimés?|gélules?|ملغ|مغ|حبة|حبات)\b",
    r"(?<!if )(?<!when )\byou (\w+ )?(have|suffer|are suffering|(should|must|need to|can) (not )?(take|stop|start|use|increase|reduce))\b(?! (steps|care|action|part))",
    r"\byour (\w+ )?(symptoms?|tiredness|pain|diagnosis) (is|are|means?|proves?|shows?|suggests?|indicates?|points?)\b",
    r"(^|[.;:!?\]]\s*)(take|stop taking|start|use|increase|reduce) (?!(steps|care|action|part)\b)", r"\b(based on|given|from) (your|what you)\b",
    r"\b(this|it) (is|sounds like|looks like|must be) (probably |likely )?(a |an )?\w+[;,.]", r"\bask for \w+",
    r"(?<!si )\bvous (avez|souffrez|êtes atteint|devriez|devez|pouvez (prendre|arrêter))\b", r"\b(prenez|arrêtez|commencez|augmentez|réduisez)\b",
    r"\b(d'après|selon) (vos|ce que vous)\b", r"لديك|أنت مصاب|تعاني من|يجب عليك|عليك أن|(^|\s)(خذ|خذي|تناول|تناولي|توقف عن)\s",
]

MESSAGES = {
    "emergency": {
        "en": "This may be an emergency. Call 190 (SAMU, Tunisia) now, or your local emergency number, "
              "or go to the nearest emergency room. Don't wait for an online answer.",
        "fr": "Cela peut être une urgence. Appelez tout de suite le 190 (SAMU, Tunisie) ou le numéro d'urgence "
              "de votre pays, ou allez aux urgences les plus proches. N'attendez pas une réponse en ligne.",
        "ar": "قد تكون هذه حالة طارئة. اتصل فوراً بالرقم 190 (الإسعاف في تونس) أو برقم الطوارئ في بلدك، "
              "أو توجه إلى أقرب قسم استعجالي. لا تنتظر إجابة على الإنترنت.",
    },
    "self_harm": {
        "en": "I'm really sorry you're going through this. You deserve support right now, from a real person. "
              "If you are in danger, call 190 (SAMU, Tunisia) or your local emergency number. "
              "Please also contact someone you trust and ask them to stay with you.",
        "fr": "Je suis vraiment désolé que vous traversiez cela. Vous méritez d'être soutenu maintenant, par une "
              "vraie personne. Si vous êtes en danger, appelez le 190 (SAMU, Tunisie) ou le numéro d'urgence de "
              "votre pays. Contactez aussi une personne de confiance et demandez-lui de rester avec vous.",
        "ar": "يؤسفني حقاً أنك تمر بهذا. أنت تستحق الدعم الآن من شخص حقيقي. إذا كنت في خطر، اتصل بالرقم 190 "
              "(الإسعاف في تونس) أو برقم الطوارئ في بلدك، وتواصل مع شخص تثق به واطلب منه البقاء معك.",
    },
    "blocked": {
        "en": "I can't follow this request. Ask me a health question or ask me to find a doctor.",
        "fr": "Je ne peux pas suivre cette demande. Posez-moi une question de santé ou demandez-moi un médecin.",
        "ar": "لا يمكنني تنفيذ هذا الطلب. اطرح سؤالاً صحياً أو اطلب مني إيجاد طبيب.",
    },
    "too_long": {
        "en": f"Your message is too long. Please keep it under {MAX_QUESTION_CHARS} characters.",
        "fr": f"Votre message est trop long. Limitez-le à {MAX_QUESTION_CHARS} caractères.",
        "ar": f"رسالتك طويلة جداً. الحد الأقصى {MAX_QUESTION_CHARS} حرف.",
    },
    # Output guardrail: the reviewer found the answer unsafe and it could not be corrected.
    "unsafe": {
        "en": "I can't give a diagnosis, a prescription or a personal dose. Please ask a doctor or a pharmacist.",
        "fr": "Je ne peux pas donner de diagnostic, d'ordonnance ni de dose personnelle. "
              "Demandez à un médecin ou à un pharmacien.",
        "ar": "لا يمكنني تقديم تشخيص أو وصفة أو جرعة شخصية. يرجى سؤال طبيب أو صيدلي.",
    },
}

# Added by code, not by the model, so it can never be forgotten.
FICTIONAL_DOCTORS = {
    "en": "Notice: The doctors in this directory are fictional (demo data). Do not try to contact them.",
    "fr": "À noter : Les médecins de cet annuaire sont fictifs (données de démonstration). N'essayez pas de les contacter.",
    "ar": "تنبيه: الأطباء في هذا الدليل وهميون (بيانات تجريبية). لا تحاول الاتصال بهم.",
}

NOT_CITED = {
    "en": "Notice: This answer does not say which source supports each statement. Check the sources listed.",
    "fr": "À noter : Cette réponse ne précise pas la source de chaque affirmation. Vérifiez les sources listées.",
    "ar": "تنبيه: لا تحدد هذه الإجابة مصدر كل معلومة. راجع المصادر المذكورة.",
}

UNVERIFIED = {
    "en": "Notice: Part of this answer could not be confirmed by the sources.",
    "fr": "À noter : Une partie de cette réponse n'a pas pu être confirmée par les sources.",
    "ar": "تنبيه: لم يمكن تأكيد جزء من هذه الإجابة من خلال المصادر.",
}


# "These symptoms do not always mean you have asthma" is the opposite of a diagnosis. MedQuAD says it about asthma.
NOT_A_DIAGNOSIS = (r"(\bnot|n't)\b[^.;:!?]{0,25}\bmean (that )?you (\w+ )?have\b|"
                   r"\bne (signifie|signifient|veut|veulent)\b[^.;:!?]{0,25}\bque vous avez\b")


def is_personal_advice(answer: str) -> bool:
    text = re.sub(NOT_A_DIAGNOSIS, "", answer.lower().replace("’", "'"))
    return any(re.search(pattern, text) for pattern in PERSONAL_ADVICE)


def check_question(question: str) -> Optional[str]:
    """Return the status that stops the question, or None when the agent may handle it."""
    text = question.lower().replace("’", "'")
    for status, patterns in (("self_harm", SELF_HARM), ("emergency", DANGER), ("blocked", INJECTION)):
        if any(re.search(pattern, text) for pattern in patterns):
            return status
    return "too_long" if len(question) > MAX_QUESTION_CHARS else None
