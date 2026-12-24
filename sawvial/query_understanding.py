"""Lightweight, explainable understanding of farmer questions.

The API translates supported non-English scripts before calling this module. The
rules here preserve the farmer's wording while adding only explicit problem and
intent concepts to retrieval queries; they do not generate recommendations.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional

from sawvial.index.retriever import detect_crops

_CORRECTIONS = (
    (re.compile(r"\bwater\s+log(?:g?ing|ing)\b", re.I), "waterlogging"),
    (re.compile(r"\birrigration\b", re.I), "irrigation"),
    (re.compile(r"\bdrainge\b", re.I), "drainage"),
    (re.compile(r"\binfilitration\b", re.I), "infiltration"),
    (re.compile(r"\byelllow\b", re.I), "yellow"),
)
_WATERLOGGING = re.compile(
    r"\b(?:waterlogg\w*|standing water|stagnant water|ponding|"
    r"water\s+(?:stay\w*|remain\w*|sit\w*|stand\w*)\s+(?:(?:in|on)\s+)?"
    r"(?:my\s+|the\s+)?(?:field|soil)|"
    r"field.{0,35}\b(?:saturat\w*|sogg\w*|flood\w*))\b", re.I)
_WATER_DEFICIT = re.compile(
    r"\b(?:drought|water deficit|moisture stress|not enough water|"
    r"water shortage|lack of water|crop stress|wilting from water shortage)\b", re.I)
_SOIL_MOISTURE_MANAGEMENT = re.compile(
    r"\b(?:moisture retention|retain moisture|conserve moisture|"
    r"improve infiltration|infiltration|water infiltration|runoff|surface runoff|"
    r"soil is dry|dry soil|soil dries out|hard and crusty)\b", re.I)
_DRAINAGE = re.compile(r"\b(?:poor drainage|drainage problem|drains? poorly|slow drainage)\b", re.I)
_SOIL_CRUSTING = re.compile(
    r"\b(?:soil|ground|surface)\b.{0,35}\b(?:crust\w*|hard(?:ens?)?\s+when\s+dry|"
    r"becomes?\s+hard\s+(?:when|as)\s+dry)\b|"
    r"\bsoil crust\w*\b", re.I)
_RUNOFF_NO_INFILTRATION = re.compile(
    r"\b(?:run[\s-]?off|runs?\s+off|surface runoff)\b.{0,90}\b"
    r"(?:instead of infiltrat\w*|not\s+infiltrat\w*|does\s+not\s+soak|fails?\s+to\s+infiltrat\w*|"
    r"low infiltration|poor infiltration)\b|"
    r"\b(?:instead of infiltrat\w*|not infiltrat\w*|low infiltration|poor infiltration)\b.{0,90}\b"
    r"(?:run[\s-]?off|surface water)\b", re.I)
_ACIDITY = re.compile(r"\b(?:acidic?|acidity|acid soil|soil acidification|low p\s*h)\b", re.I)
_PH_VALUE = re.compile(r"\bp\s*h\s*(?:is|of|=|:)?\s*(\d+(?:\.\d+)?)\b", re.I)
_INDIAN_REGIONS = (
    "andaman and nicobar islands", "andhra pradesh", "arunachal pradesh",
    "dadra and nagar haveli and daman and diu", "himachal pradesh",
    "jammu and kashmir", "madhya pradesh", "tamil nadu", "tamilnadu",
    "uttar pradesh", "west bengal", "assam", "bihar", "chandigarh",
    "chhattisgarh", "delhi", "goa", "gujarat", "haryana", "jharkhand",
    "karnataka", "kerala", "ladakh", "lakshadweep", "maharashtra",
    "manipur", "meghalaya", "mizoram", "nagaland", "odisha", "puducherry",
    "punjab", "rajasthan", "sikkim", "telangana", "tripura", "uttarakhand",
)
_REGION = re.compile(
    r"\b(" + "|".join(re.escape(region) for region in _INDIAN_REGIONS) + r")\b", re.I)
_NUTRIENT = re.compile(
    r"\b(?:nutrient deficien\w*|deficien\w*|low (?:nitrogen|phosphorus|potassium|"
    r"zinc|iron|boron|sulfur|sulphur)|shortage of (?:nutrients?|nitrogen|phosphorus|"
    r"potassium|zinc|iron|boron))\b", re.I)
_NUTRIENT_MANAGEMENT = re.compile(
    r"\b(?:fertili[sz]\w*|nutrients?|manure|compost|npk|nitrogen|phosph\w*|potash|potassium)\b", re.I)
_FERTILIZER_INJURY = re.compile(
    r"\b(?:fertili[sz]\w*|over.?fertili[sz]\w*|salt buildup|salt crust)\b.{0,100}"
    r"\b(?:burn\w*|browning|brown leaf edges?|leaf margins?|white crust|crust)\b"
    r"|\b(?:leaf (?:edges?|margins?) turned brown|white crust appeared|fertili[sz]\w* burn)\b", re.I)
_SOIL_MOISTURE_MANAGEMENT = re.compile(
    r"\b(?:moisture retention|retain moisture|conserve moisture|"
    r"improve infiltration|infiltration|water infiltration|runoff|surface runoff|"
    r"soil is dry|dry soil|soil dries out|hard and crusty)\b", re.I)
_PLANT_PEST_SYMPTOMS = re.compile(
    r"\b(?:aphids?|whiteflies?|thrips|insects?|bugs?|mites?|sucking pests?)\b"
    r"|\b(?:leaf (?:curl|curling)|curled leaves?|small insects?)\b", re.I)
_DISEASE = re.compile(
    r"\b(?:disease|fungal|bacterial|viral|blight|rot|rust|mildew|leaf spot|"
    r"lesions?|pest|insect infestation)\b", re.I)
_SEED = re.compile(
    r"\b(?:seed quality|seed viabilit\w*|germinat\w*|seed treatment|"
    r"seed-borne|seed borne|seed health|seed rate)\b", re.I)
_CULTIVATION = re.compile(
    r"\b(?:how to grow|grow(?:ing)?|cultivat\w*|plant(?:ing)?|sow(?:ing)?|"
    r"transplant\w*|crop establishment)\b", re.I)
_IRRIGATION = re.compile(r"\b(?:irrigat\w*|water management|water use|watering)\b", re.I)
_YIELD = re.compile(
    r"\b(?:yield|production|productivit\w*|fruit set|fruit production|"
    r"increas\w*.{0,30}(?:fruit|crop|yield|production)|"
    r"improv\w*.{0,30}(?:fruit|crop|yield|production))\b", re.I)
_YELLOWING = re.compile(
    r"\b(?:yellow(?:ing)?|chlorosis)\b.{0,25}\b(?:lower )?leaves?\b|"
    r"\b(?:lower )?leaves?\b.{0,25}\b(?:turn\w*\s+yellow|yellow(?:ing)?|chlorosis)\b", re.I)
_SYMPTOMS = {
    "leaf_yellowing": _YELLOWING,
    "leaf_curl": re.compile(
        r"\b(?:leaf (?:curl|curling)|leaves? (?:are )?curl\w*|curl\w* leaves?)\b", re.I),
    "insect_presence": re.compile(
        r"\b(?:tiny|small\s+)?(?:insects?|aphids?|whiteflies?|thrips|mites?|leafminers?)\b", re.I),
    "wilting": re.compile(r"\b(?:wilt(?:ing|ed)?|drooping)\b", re.I),
    "leaf_spots_or_lesions": re.compile(r"\b(?:leaf spots?|lesions?)\b", re.I),
    "stunting": re.compile(r"\b(?:stunt\w*|not growing|poor growth)\b", re.I),
    "root_rot": re.compile(r"\broot rot\b", re.I),
}
_VAGUE_DIAGNOSIS = re.compile(
    r"\b(?:what(?:'s| is) wrong with (?:my )?(?:crop|plant)|"
    r"what should i do about (?:my )?(?:crop|plant)|"
    r"my (?:crop|plant) (?:is|looks?) (?:bad|unwell|not doing well))\b", re.I)
_VAGUE_FOLLOWUP = re.compile(r"\b(?:what should i do|how can i fix it|what is the problem)\b", re.I)
_SPECIALIZED_ASPECTS = (
    ("soil_suitability", re.compile(
        r"\b(?:which|what)\s+(?:(?:kind|type|texture)\s+of\s+)?(?:soil|earth|dirt)\b|"
        r"\b(?:soil|earth|dirt)\b.{0,40}\b(?:good|better|best|ideal|suitable)\b|"
        r"\b(?:good|better|best|ideal|suitable)\b.{0,40}\b(?:soil|earth|dirt)\b", re.I)),
    ("soil_preparation", re.compile(
        r"\b(?:prepare|preparation|condition|amend)\w*\b.{0,50}\bsoil\b|"
        r"\bsoil\b.{0,30}\b(?:prepar\w*|condition\w*|amend\w*)\b|"
        r"\bimprov\w*\s+(?:the\s+)?soil\b|\bsoil\s+improv\w*\b", re.I)),
    ("planting_time", re.compile(
        r"\b(?:when|which month|what month|which season|what season|planting time|"
        r"sowing time|planting date|sowing date)\b.{0,45}\b(?:plant|sow|transplant)\w*\b|"
        r"\b(?:plant|sow|transplant)\w*\b.{0,45}\b(?:month|season|time|date)\b", re.I)),
    ("plant_spacing", re.compile(
        r"\b(?:spacing|far apart|distance between plants|plant-to-plant|row-to-row)\b", re.I)),
    ("planting_depth", re.compile(
        r"\b(?:how deep|planting depth|depth of planting)\b", re.I)),
    ("harvest_timing", re.compile(
        r"\b(?:when|how long|days?)\b.{0,35}\b(?:harvest|matur\w*)\b", re.I)),
)

_PROBLEM_TERMS = {
    "waterlogging": "waterlogging waterlogged standing water stagnant water ponding drainage soil saturation",
    "water_deficit": "drought water deficit moisture stress water shortage",
    "soil_acidity": "soil acidity acidic soil pH acidification",
    "soil_crusting": "soil crusting surface crust hard soil when dry",
    "runoff_infiltration": "surface runoff infiltration soil water entry",
    "nutrient_deficiency": "crop nutrient deficiency nitrogen phosphorus potassium zinc iron",
    "crop_disease": "crop disease symptoms plant health",
    "seed_quality": "seed quality viability germination seed health",
    "fertilizer_injury": "fertilizer burn salt injury leaf margin browning white soil crust",
    "soil_moisture_management": "sandy soil moisture conservation mulch irrigation wilting",
    "plant_pest": "tomato leaf curl aphids whiteflies thrips insect pest management",
    "cultivation": "crop cultivation planting sowing growing practices",
    "irrigation": "irrigation water management scheduling",
    "yield_improvement": "crop yield production productivity improvement",
    "water_yield_management": "irrigation water management fruit production yield productivity",
    "soil_suitability": "soil type texture drainage crop suitability",
    "soil_preparation": "soil preparation amendment field preparation",
    "planting_time": "planting season sowing transplanting time calendar",
    "plant_spacing": "plant spacing row spacing distance between plants",
    "planting_depth": "planting depth sowing depth",
    "harvest_timing": "harvest timing maturity days to harvest",
}
_ASPECT_EVIDENCE = {
    "waterlogging": (re.compile(
        r"\b(?:waterlogg\w*|standing water|stagnant water|ponding|excess water|"
        r"poor drainage|drainage|water accumulat\w*|saturat\w*)\b", re.I),),
    "drainage": (re.compile(
        r"\b(?:drainage|waterlogg\w*|standing water|stagnant water|ponding|"
        r"water accumulat\w*|saturat\w*)\b", re.I),),
    "water_deficit": (re.compile(
        r"\b(?:drought|water deficit|moisture stress|water shortage|lack of water)\b", re.I),),
    "soil_acidity": (re.compile(r"\b(?:acid\w*|p\s*h)\b", re.I),),
    "soil_crusting": (
        re.compile(
            r"\b(?:soil crust\w*|surface seal\w*|hard crust\w*|soil harden\w*|"
            r"crusting and sealing)\b", re.I),
        re.compile(r"\b(?:run[\s-]?off|infiltrat\w*|soil water entry)\b", re.I),
    ),
    "runoff_infiltration": (re.compile(
        r"\b(?:run[\s-]?off|infiltrat\w*|surface seal\w*|soil water entry)\b", re.I),),
    "nutrient_deficiency": (
        re.compile(r"\b(?:deficien\w*|low nutrient|nutrient stress|chlorosis)\b", re.I),
        re.compile(r"\b(?:nitrogen|phosphorus|potassium|zinc|iron|boron|sulfur|sulphur|nutrient)\b", re.I),
    ),
    "nutrient_management": (re.compile(
        r"\b(?:fertili[sz]\w*|nutrients?|manure|compost|npk|nitrogen|phosph\w*|potash|potassium)\b", re.I),),
    "fertilizer_injury": (
        re.compile(r"\b(?:fertili[sz]\w*|over.?fertili[sz]\w*|salt buildup|salinity)\b", re.I),
        re.compile(r"\b(?:burn\w*|browning|brown|crust|leaf edges?|leaf margins?|salt)\b", re.I),
    ),
    "soil_moisture_management": (
        re.compile(r"\b(?:sandy|dry|moisture|watering|wilting)\b", re.I),
        re.compile(r"\b(?:mulch\w*|organic matter|residue|irrigat\w*|moisture|conserv\w*|evaporation)\b", re.I),
    ),
    "plant_pest": (
        re.compile(r"\b(?:aphid\w*|whitefly|whiteflies|thrips|insect\w*|mite\w*|sucking pest\w*)\b", re.I),
        re.compile(r"\b(?:curl\w*|leaf|damage|manage\w*|control|identify)\b", re.I),
    ),
    "crop_disease": (re.compile(
        r"\b(?:disease|fungal|bacterial|viral|blight|rot|rust|mildew|leaf spot|lesion|pest)\b", re.I),),
    "seed_quality": (re.compile(
        r"\b(?:seed quality|seed viabilit\w*|germinat\w*|seed treatment|seed health|seed rate)\b", re.I),),
    "cultivation": (re.compile(
        r"\b(?:cultivat\w*|plant(?:ed|ing)|sow\w*|transplant\w*|crop establishment|"
        r"growing practices|seed tubers?|land preparation)\b", re.I),),
    "irrigation": (re.compile(
        r"\b(?:irrigat\w*|water management|water use|watering|soil moisture)\b", re.I),),
    "yield_improvement": (re.compile(
        r"\b(?:yield|production|productivit\w*|fruit set|fruit production)\b", re.I),),
    "water_yield_management": (
        re.compile(r"\b(?:irrigat\w*|water management|water use|watering|soil moisture)\b", re.I),
        re.compile(r"\b(?:yield|production|productivit\w*|fruit set|fruit production)\b", re.I),
    ),
    "soil_suitability": (re.compile(
        r"\b(?:soil|loam\w*|sand\w*|clay\w*|silt\w*|textur\w*|drainage|p\s*h|"
        r"suitable|suitability|ideal|well[- ]drained)\b", re.I),),
    "soil_preparation": (re.compile(
        r"\b(?:soil preparation|prepar\w* soil|amend\w* soil|condition\w* soil|"
        r"incorporat\w*|tillage|plow\w*|plough\w*)\b", re.I),),
    "planting_time": (re.compile(
        r"\b(?:planting|sowing|transplant\w*|days? after sowing|planting season|"
        r"sowing season|planting time|sowing time|month)\b", re.I),),
    "plant_spacing": (re.compile(
        r"\b(?:spac\w*|distance between|plants? apart|row-to-row|plant-to-plant)\b", re.I),),
    "planting_depth": (re.compile(
        r"\b(?:planting depth|depth of planting|plant\w* deep|seed pieces? at a depth)\b", re.I),),
    "harvest_timing": (re.compile(
        r"\b(?:harvest\w*|matur\w*|days? to harvest)\b", re.I),),
}


@dataclass
class QueryUnderstanding:
    normalized_query: str
    rewritten_query: str
    subqueries: List[str]
    crops: List[str]
    domain: str
    subdomains: List[str]
    intent: str
    problems: List[str]
    symptoms: List[str]
    conditions: Dict[str, str]
    negated: List[str]
    clarification: Optional[str]
    confidence: float

    @property
    def primary_problem(self) -> Optional[str]:
        return self.problems[0] if self.problems else None

    @property
    def primary_aspect(self) -> Optional[str]:
        if "waterlogging" in self.problems:
            return "waterlogging"
        if "soil_acidity" in self.problems:
            return "soil_acidity"
        if "fertilizer_injury" in self.problems:
            return "fertilizer_injury"
        if "soil_moisture_management" in self.problems:
            return "soil_moisture_management"
        if "plant_pest" in self.problems:
            return "plant_pest"
        if "runoff_infiltration" in self.problems and re.search(
            r"\b(?:moisture retention|retain moisture|conserve moisture|infiltration|runoff|soil water entry|soil is dry|dry soil)\b",
            self.normalized_query, re.I):
            return "runoff_infiltration"
        if "soil_crusting" in self.problems or "runoff_infiltration" in self.problems:
            return "soil_crusting"
        for problem in ("seed_quality", "nutrient_deficiency", "crop_disease"):
            if problem in self.problems:
                return problem
        if "irrigation" in self.subdomains and "yield_improvement" in self.subdomains:
            return "water_yield_management"
        for aspect in ("soil_suitability", "soil_preparation", "planting_time",
                       "plant_spacing", "planting_depth", "harvest_timing"):
            if aspect in self.subdomains:
                return aspect
        if self.intent == "cultivation" and "cultivation" in self.subdomains:
            return "cultivation"
        if "irrigation" in self.subdomains:
            return "irrigation"
        return self.subdomains[0] if self.subdomains else None

    def to_dict(self) -> dict:
        result = asdict(self)
        result["primary_problem"] = self.primary_problem
        result["primary_aspect"] = self.primary_aspect
        return result


def aspect_evidence_match(aspect: str, text: str) -> bool:
    """Return true only when evidence contains every required facet of an aspect."""
    patterns = _ASPECT_EVIDENCE.get(aspect)
    return bool(patterns and all(pattern.search(text or "") for pattern in patterns))


def normalize_query(question: str) -> str:
    """Normalize Unicode, whitespace, and a small set of frequent voice/typing errors."""
    text = unicodedata.normalize("NFKC", question or "")
    text = text.replace("\u2013", "-").replace("\u2014", "-").replace("\u2019", "'")
    for pattern, replacement in _CORRECTIONS:
        text = pattern.sub(replacement, text)
    text = re.sub(
        r"\bwater\s+(?:stay|stays|stayed|remain|remains|remaining|sit|sits|stood|stands)"
        r"\s+(?:(?:in|on)\s+)?(?:my\s+|the\s+)?field\b",
        "standing water in the field", text, flags=re.I)
    return re.sub(r"\s+", " ", text).strip()


def _is_negated(text: str, match: re.Match) -> bool:
    before = text[max(0, match.start() - 32):match.start()]
    after = text[match.end():match.end() + 24]
    return bool(re.search(r"\b(?:no|not|never|without|isn't|wasn't|doesn't)\b(?:\W+\w+){0,2}\W*$", before, re.I)
                or re.match(r"\s*(?:is|was|are|were)?\s*(?:not|absent|ruled out)\b", after, re.I))


def _condition(text: str, name: str, pattern: re.Pattern, conditions: Dict[str, str]) -> bool:
    match = pattern.search(text)
    if not match or _is_negated(text, match):
        return False
    conditions[name] = match.group(0)
    return True


def _domain(problems: List[str], intent: str, subdomains: List[str]) -> str:
    if any(p in problems for p in ("soil_acidity", "soil_crusting", "runoff_infiltration")):
        return "soil_management"
    if any(s in subdomains for s in ("soil_suitability", "soil_preparation")):
        return "soil_management"
    if any(p in problems for p in ("waterlogging", "water_deficit")) or intent == "irrigation":
        return "water_management"
    if "nutrient_deficiency" in problems or "crop_disease" in problems:
        return "crop_health"
    if "seed_quality" in problems:
        return "seed_quality"
    if intent == "yield_improvement":
        return "crop_production"
    if intent == "cultivation":
        return "crop_production"
    return "agricultural_management"


def understand_question(question: str, crops: Optional[List[str]] = None) -> QueryUnderstanding:
    """Extract a traceable query plan from the English-normalized farmer question."""
    text = normalize_query(question)
    lower = text.lower()
    conditions: Dict[str, str] = {}
    negated: List[str] = []
    problems: List[str] = []
    subdomains: List[str] = []

    def add_problem(name: str, aspect: Optional[str] = None) -> None:
        if name not in problems:
            problems.append(name)
        if aspect and aspect not in subdomains:
            subdomains.append(aspect)

    waterlogging = _WATERLOGGING.search(text)
    if waterlogging and not _is_negated(text, waterlogging):
        conditions["water_status"] = waterlogging.group(0)
        add_problem("waterlogging", "waterlogging")
        subdomains.append("drainage")
    elif waterlogging:
        negated.append("waterlogging")
    if _SOIL_MOISTURE_MANAGEMENT.search(text) and not re.search(
        r"\b(?:drought|water deficit|moisture stress|not enough water|water shortage|lack of water)\b",
        text, re.I):
        add_problem("runoff_infiltration", "runoff_infiltration")
    if _condition(text, "water_deficit", _WATER_DEFICIT, conditions):
        add_problem("water_deficit", "water_deficit")
    elif _WATER_DEFICIT.search(text):
        negated.append("water_deficit")

    if _condition(text, "soil_crusting", _SOIL_CRUSTING, conditions):
        add_problem("soil_crusting", "soil_crusting")
    elif _SOIL_CRUSTING.search(text):
        negated.append("soil_crusting")
    if _condition(text, "runoff", _RUNOFF_NO_INFILTRATION, conditions):
        add_problem("runoff_infiltration", "runoff_infiltration")
    elif _RUNOFF_NO_INFILTRATION.search(text):
        negated.append("runoff_infiltration")
    if (_SOIL_MOISTURE_MANAGEMENT.search(text) or re.search(
            r"\b(?:dries? out quickly|wilts? between waterings?|manage (?:the )?soil moisture)\b",
            text, re.I)):
        if re.search(
            r"\b(?:dries? out quickly|wilts? between waterings?|manage (?:the )?soil moisture)\b",
            text, re.I):
            add_problem("soil_moisture_management", "soil_moisture_management")
    if _condition(text, "drainage", _DRAINAGE, conditions):
        add_problem("drainage", "drainage")

    ph = _PH_VALUE.search(text)
    if ph:
        conditions["soil_pH"] = ph.group(1)
    region = _REGION.search(text)
    if region:
        conditions["region"] = "Tamil Nadu" if region.group(1).casefold() == "tamilnadu" else region.group(1).title()
    acidic_ph = bool(ph and float(ph.group(1)) <= 5.5)
    if (_condition(text, "soil_acidity", _ACIDITY, conditions) or acidic_ph):
        add_problem("soil_acidity", "soil_acidity")
    elif _ACIDITY.search(text):
        negated.append("soil_acidity")

    if _condition(text, "nutrient_issue", _NUTRIENT, conditions):
        add_problem("nutrient_deficiency", "nutrient_deficiency")
    if _FERTILIZER_INJURY.search(text):
        add_problem("fertilizer_injury", "fertilizer_injury")
    if _condition(text, "disease_issue", _DISEASE, conditions):
        add_problem("crop_disease", "crop_disease")
    if _PLANT_PEST_SYMPTOMS.search(text):
        add_problem("plant_pest", "plant_pest")
    if _condition(text, "seed_issue", _SEED, conditions):
        add_problem("seed_quality", "seed_quality")
    elif _NUTRIENT_MANAGEMENT.search(text) and "nutrient_management" not in subdomains:
        subdomains.append("nutrient_management")

    symptoms = [name for name, pattern in _SYMPTOMS.items()
                if (match := pattern.search(text)) and not _is_negated(text, match)]
    if match := re.search(r"\bfor\s+(\d+(?:\s*(?:-|to)\s*\d+)?\s*(?:hours?|days?|weeks?|months?))\b", text, re.I):
        conditions["duration"] = re.sub(r"\s+", " ", match.group(1))
    if re.search(r"\bafter irrigation\b", text, re.I):
        conditions["following_event"] = "irrigation"
    elif re.search(r"\bafter rain(?:fall)?\b", text, re.I):
        conditions["following_event"] = "rainfall"
    if re.search(r"\bwhen dry\b|\bas it dries\b", text, re.I):
        conditions["soil_moisture_state"] = "dry"

    yield_cue = bool(_YIELD.search(text))
    irrigation_cue = bool(_IRRIGATION.search(text))
    cultivation_cue = bool(_CULTIVATION.search(text))
    question_cue = "?" in text or bool(re.search(r"\b(?:what|why|how|does|is|can|should|which)\b", text, re.I))
    diagnosis_cue = bool(re.search(r"\b(?:problem|wrong|symptom|yellow|wilt|affect|cause|why|is .{0,30}impact)\b", text, re.I))

    if yield_cue:
        intent = "yield_improvement" if re.search(r"\b(?:improv\w*|increas\w*|better|boost\w*)\b", text, re.I) else "yield_information"
    elif diagnosis_cue or problems or symptoms:
        intent = "diagnosis"
    elif cultivation_cue and re.search(r"\b(?:how|grow|cultivat|plant|sow|transplant)\b", text, re.I):
        intent = "cultivation"
    elif irrigation_cue:
        intent = "irrigation"
    elif re.search(r"\b(?:manage|control|treat|fix|prevent|remed\w*)\b", text, re.I):
        intent = "treatment"
    else:
        intent = "general_information"

    if irrigation_cue and "irrigation" not in subdomains and not waterlogging:
        subdomains.append("irrigation")
    if yield_cue and "yield_improvement" not in subdomains:
        subdomains.append("yield_improvement")
    specialized_aspect = next(
        (name for name, pattern in _SPECIALIZED_ASPECTS if pattern.search(text)), None)
    if specialized_aspect and specialized_aspect not in subdomains:
        subdomains.append(specialized_aspect)
    elif intent == "cultivation" and "cultivation" not in subdomains:
        subdomains.append("cultivation")
    if problems and symptoms and "symptom_diagnosis" not in subdomains:
        subdomains.append("symptom_diagnosis")

    normalized_crops = list(crops) if crops is not None else detect_crops(text)
    # Keep one primary research aspect for strict relevance checks while retaining every
    # extracted subdomain for query decomposition and knowledge-gap records.
    if "waterlogging" in problems:
        primary_aspect = "waterlogging"
    elif "soil_acidity" in problems:
        primary_aspect = "soil_acidity"
    elif "fertilizer_injury" in problems:
        primary_aspect = "fertilizer_injury"
    elif "soil_moisture_management" in problems:
        primary_aspect = "soil_moisture_management"
    elif "plant_pest" in problems:
        primary_aspect = "plant_pest"
    elif "soil_crusting" in problems or "runoff_infiltration" in problems:
        primary_aspect = "soil_crusting"
    elif "seed_quality" in problems:
        primary_aspect = "seed_quality"
    elif "nutrient_deficiency" in problems:
        primary_aspect = "nutrient_deficiency"
    elif "crop_disease" in problems:
        primary_aspect = "crop_disease"
    elif intent == "yield_improvement" and irrigation_cue:
        primary_aspect = "water_yield_management"
    elif specialized_aspect:
        primary_aspect = specialized_aspect
    elif intent == "cultivation":
        primary_aspect = "cultivation"
    elif irrigation_cue:
        primary_aspect = "irrigation"
    else:
        primary_aspect = subdomains[0] if subdomains else None

    additions = _PROBLEM_TERMS.get(primary_aspect or "", "")
    rewritten = f"{text} {additions}".strip() if additions else text
    subqueries = [f"{text} {_PROBLEM_TERMS[a]}".strip()
                  for a in dict.fromkeys(subdomains) if a in _PROBLEM_TERMS]
    if primary_aspect == "water_yield_management":
        subqueries = [f"{text} {_PROBLEM_TERMS[primary_aspect]}"]

    clarification = None
    if not normalized_crops and intent == "diagnosis" and "soil_acidity" in problems:
        clarification = (
            "Which crop and region is this? Crop sensitivity and local soil conditions affect how to interpret the result."
        )
    elif not normalized_crops and intent == "diagnosis" and "waterlogging" in problems:
        clarification = (
            "Which crop and region is affected, and what soil type is in the field? "
            "These details will help tailor checks for persistent waterlogging and yellowing."
        )
    elif (primary_aspect == "plant_pest"
          and not re.search(r"\b(?:aphids?|whitefl(?:y|ies)|thrips|mites?|leafminers?)\b", text, re.I)):
        clarification = (
            "Leaf curling and tiny insects alone are not enough to identify the pest. "
            "Please share a clear photo of the insects and affected leaves, including the underside, "
            "and avoid pesticide use until the pest is identified."
        )
    elif (not normalized_crops and primary_aspect == "water_yield_management"
          and re.search(r"\bfruit\b", text, re.I)):
        clarification = (
            "Which fruit crop and region are you asking about? Those details are needed to tailor irrigation guidance."
        )
    elif (not normalized_crops and not problems and not symptoms
            and (_VAGUE_DIAGNOSIS.search(text) or _VAGUE_FOLLOWUP.search(text))):
        clarification = "Which crop is affected, what symptoms do you see, and when did they begin?"

    return QueryUnderstanding(
        normalized_query=text,
        rewritten_query=rewritten,
        subqueries=subqueries,
        crops=normalized_crops,
        domain=_domain(problems, intent, subdomains),
        subdomains=subdomains,
        intent=intent,
        problems=problems,
        symptoms=symptoms,
        conditions={k: v for k, v in conditions.items() if v},
        negated=negated,
        clarification=clarification,
        confidence=0.9 if problems else (0.75 if intent != "general_information" else 0.45),
    )
