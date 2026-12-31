"""Extra agent, medicine leaflets: official US labels from openFDA (free, no API key).

The model finds the medicine and what is asked about it; code picks the matching sections of the leaflet.
The dosage section is never read, so the assistant cannot give a dose from it.
Only the name of a medicine is sent to openFDA, never the question.
"""

import re

import requests

URL = "https://api.fda.gov/drug/label.json"
MAX_CHARS = 700
MAX_MEDICINES = 2

# topic -> leaflet sections, best first (prescription leaflets and over-the-counter ones use different names)
SECTIONS = {
    "uses": ["indications_and_usage", "purpose"],
    "side_effects": ["adverse_reactions", "stop_use", "warnings"],
    "interactions": ["drug_interactions", "ask_doctor_or_pharmacist", "ask_doctor", "warnings"],
    "warnings": ["boxed_warning", "contraindications", "do_not_use", "ask_doctor", "warnings_and_cautions", "warnings"],
}
# The leaflets use American names.
US_NAMES = {"paracetamol": "acetaminophen", "paracétamol": "acetaminophen", "doliprane": "acetaminophen",
            "salbutamol": "albuterol", "ventoline": "albuterol", "adrenaline": "epinephrine",
            "glibenclamide": "glyburide", "aspirine": "aspirin", "ibuprofène": "ibuprofen"}

PROMPT = """[MEDICINE]
Read a request about medicines. Reply with one JSON object and nothing else:
{"medicines": ["name"], "topic": "uses"}
- medicines: the medicines named in the request, in English, generic name, at most 2. [] if none is named.
- topic: one of "uses", "side_effects", "interactions", "warnings".
Never add a medicine that the request does not name.
"""


def find_label(name: str):
    """The leaflet whose active ingredients are closest to `name`, or None."""
    name = re.sub(r'[^\w\s-]', "", name).strip().lower()
    name = US_NAMES.get(name, name)
    if not name:
        return None
    try:
        reply = requests.get(URL, timeout=15, params={
            "search": f'(openfda.generic_name:"{name}" openfda.brand_name:"{name}")', "limit": 20})
    except requests.RequestException as error:
        raise ConnectionError("Medicine leaflets unavailable: openFDA cannot be reached") from error
    if reply.status_code == 404:        # openFDA's way of saying "no result"
        return None
    if not reply.ok:
        raise ConnectionError(f"Medicine leaflets unavailable: openFDA answered {reply.status_code}")
    # "metformin" also finds sitagliptin + metformin: the shortest ingredient list is the plain medicine.
    return min(reply.json()["results"], key=lambda label: len(label["openfda"]["generic_name"][0]))


def excerpt(text: str, around: str = "") -> str:
    """The start of a section, or the part that names the other medicine of an interaction question."""
    text = re.sub(r"\s+", " ", text).strip()
    place = text.lower().find(around.lower()) if around else -1
    start = max(0, place - MAX_CHARS // 2)
    start = text.find(" ", start) + 1 if start else 0       # do not start in the middle of a word
    return ("..." if start else "") + text[start:start + MAX_CHARS]


def search_medicines(query: str, llm) -> list:
    wanted = llm.json(PROMPT, f"Request: {query}", "medicine_lookup", default={})
    names = wanted.get("medicines")
    names = [str(name) for name in names if name][:MAX_MEDICINES] if isinstance(names, list) else []
    topic = wanted.get("topic") if wanted.get("topic") in SECTIONS else "warnings"
    sources, named = [], {}
    for name in names:
        label = find_label(name)
        if not label:
            continue
        others = [US_NAMES.get(n.lower(), n) for n in names if n != name]
        found = [section for section in SECTIONS[topic] if label.get(section)]
        if others:      # prefer a section that names the other medicine
            found.sort(key=lambda section: others[0].lower() not in label[section][0].lower())
        for section in found[:1 if others else 2]:
            generic = label["openfda"]["generic_name"][0].capitalize()
            sources.append({
                "type": "medicines", "key": f"medicines:{label['set_id']}:{section}",
                "title": f"{generic}: {section.replace('_', ' ')} (official US leaflet)",
                "content": excerpt(label[section][0], others[0] if others else ""),
                "url": f"https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid={label['set_id']}",
                "query": f"{generic}, {topic.replace('_', ' ')}"})
            named[sources[-1]["key"]] = bool(others) and others[0].lower() in label[section][0].lower()
    # One leaflet names the other medicine: the one that does not would only confuse the answer.
    return [source for source in sources if named[source["key"]]] or sources
