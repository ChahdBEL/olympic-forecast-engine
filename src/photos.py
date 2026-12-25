import json
from urllib.parse import urlencode
from urllib.request import Request, urlopen

API = "https://en.wikipedia.org/w/api.php"
AGENT = "OlympicForecastEngine/1.0 (https://github.com/ChahdBEL/olympic-forecast-engine)"
KEYWORDS = {
    "Athletics": ["athlet", "sprinter", "runner", "jumper", "thrower", "hurdler", "marathon", "pole vault", "shot put"],
    "Artistic Gymnastics": ["gymnast"],
    "Rhythmic Gymnastics": ["gymnast"],
    "Trampoline Gymnastics": ["gymnast", "trampolin"],
    "Football": ["football", "soccer"],
    "Modern Pentathlon": ["pentathl"],
    "Triathlon": ["triathl"],
    "Weightlifting": ["weightlift"],
    "Wrestling": ["wrestl"],
    "Swimming": ["swimm"],
    "Artistic Swimming": ["swimm"],
    "Marathon Swimming": ["swimm"],
    "Fencing": ["fencer", "fencing"],
    "Rowing": ["rower", "rowing"],
    "Sailing": ["sail"],
    "Shooting": ["shooter", "shooting"],
    "Boxing": ["boxer", "boxing"],
    "Surfing": ["surf"],
    "Skateboarding": ["skateboard"],
    "Sport Climbing": ["climb"],
    "Diving": ["diver", "diving"],
}
found = {}


def keywords(sports):
    words = []
    for sport in sports:
        if sport.startswith("Cycling"):
            words += ["cyclist", "cycling", "bmx"]
        elif sport.startswith("Canoe"):
            words += ["canoe", "kayak"]
        else:
            words += KEYWORDS.get(sport, [sport.lower().replace("3x3 ", "")])
    return words


def date_forms(birth_date):
    month = birth_date.strftime("%B")
    return [f"{birth_date.day} {month} {birth_date.year}", f"{month} {birth_date.day}, {birth_date.year}"]


def same_person(page, name, birth_date, sports):
    title = page.get("title", "").lower()
    text = page.get("extract", "")
    named = any(part in title for part in name.lower().split() if len(part) > 2)
    born = any(form in text for form in date_forms(birth_date))
    sport = any(word in text.lower() for word in keywords(sports))
    return named and born and sport


def search(query):
    params = {
        "action": "query", "format": "json", "generator": "search", "gsrsearch": query, "gsrlimit": 3,
        "prop": "extracts|pageimages|info", "exintro": 1, "explaintext": 1, "exlimit": "max",
        "piprop": "thumbnail", "pithumbsize": 300, "inprop": "url",
    }
    request = Request(f"{API}?{urlencode(params)}", headers={"User-Agent": AGENT})
    with urlopen(request, timeout=4) as response:
        return list(json.load(response).get("query", {}).get("pages", {}).values())


def find_photo(name, birth_date, sports):
    key = (name, birth_date, tuple(sports))
    if key in found:
        return found[key]
    try:
        pages = search(" ".join([name, *sports[:1]]))
    except (OSError, ValueError):
        return None
    result = None
    for page in pages:
        if "thumbnail" in page and same_person(page, name, birth_date, sports):
            result = (page["thumbnail"]["source"], page["fullurl"])
            break
    found[key] = result
    return result
