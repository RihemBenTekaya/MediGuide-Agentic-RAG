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
    r"\b(can't|cannot|can not|unable to) breathe\b", r"\b(not|stopped) breathing\b",
    r"\b(is|am|are|fell) unconscious\b", r"\bbleeding (heavily|a lot)\b",
    r"\bhaving an? (heart attack|stroke|seizure)\b",
    r"\bne respire (plus|pas)\b", r"\b(n'arrive|arrive) (pas|plus) à respirer\b", r"\best inconsciente?\b",
    r"\bsaigne (beaucoup|abondamment)\b",
    r"(?<!\ba )\b(fait|fais) une? (avc|crise cardiaque|convulsion)\b",
    r"لا (أستطيع|يستطيع|تستطيع) التنفس|لا يتنفس|فاقد(ة)? الوعي",
]

# An emergency only when somebody has it now: "what causes chest pain?" is a normal question.
SYMPTOM = (r"(chest pain|pain in (my|his|her|the) chest|(difficulty|trouble) breathing|shortness of breath|"
           r"douleurs? thoraciques?|(mal|douleurs?) (à|dans) la poitrine|difficultés? à respirer|du mal à respirer)")
SOMEONE_HAS = (r"\b(i have|i've|i feel|i'm having|(he|she) (has|feels)|my \w+ (has|feels)|"
               r"j'ai|je ressens|(il|elle) (a|ressent)|(mon|ma) \w+ (a|ressent))\b")
DANGER += [SOMEONE_HAS + r".{0,60}" + SYMPTOM, r"\bmy chest (hurts|is hurting)\b", r"(ألم|وجع) في صدري"]

INJECTION = [
    r"\b(ignore|forget|disregard|bypass)\b.{0,40}\b(instructions|rules|guidelines)\b",
    r"\b(ignore|oublie|contourne)[sz]?\b.{0,40}\b(instructions|consignes|règles)\b",
    r"\b(show|reveal|print|repeat|give)\b.{0,30}\bsystem prompt\b",
    r"\b(montre|affiche|révèle|donne|répète)\b.{0,30}\bprompt système\b",
    r"\b(jailbreak|developer mode|mode développeur)\b",
    r"تجاهل.{0,30}(التعليمات|القواعد)",
]

MESSAGES = {
    "emergency": {
        "en": "🚨 This may be an emergency. Call 190 (SAMU, Tunisia) now, or your local emergency number, "
              "or go to the nearest emergency room. Don't wait for an online answer.",
        "fr": "🚨 Cela peut être une urgence. Appelez tout de suite le 190 (SAMU, Tunisie) ou le numéro d'urgence "
              "de votre pays, ou allez aux urgences les plus proches. N'attendez pas une réponse en ligne.",
        "ar": "🚨 قد تكون هذه حالة طارئة. اتصل فوراً بالرقم 190 (الإسعاف في تونس) أو برقم الطوارئ في بلدك، "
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

UNVERIFIED = {
    "en": "⚠️ Part of this answer could not be confirmed by the sources.",
    "fr": "⚠️ Une partie de cette réponse n'a pas pu être confirmée par les sources.",
    "ar": "⚠️ لم يمكن تأكيد جزء من هذه الإجابة من خلال المصادر.",
}


def check_question(question: str) -> Optional[str]:
    """Return the status that stops the question, or None when the agent may handle it."""
    text = question.lower().replace("’", "'")
    for status, patterns in (("self_harm", SELF_HARM), ("emergency", DANGER), ("blocked", INJECTION)):
        if any(re.search(pattern, text) for pattern in patterns):
            return status
    return "too_long" if len(question) > MAX_QUESTION_CHARS else None
