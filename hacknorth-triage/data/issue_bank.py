"""Hand-written grievance templates in English, Tamil, Hindi, Telugu and Tanglish (code-mixed).
amb* issues are deliberately ambiguous between two departments (for error analysis)."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Issue:
    id: str
    dept: str
    urg: object          # "low" | "medium" | "high" | callable(n) -> str
    cue: str
    texts: dict
    ambiguous: bool = False

    @property
    def uses_n(self):
        return "{n}" in self.texts["en"]

    def urgency(self, n=None):
        return self.urg(n) if callable(self.urg) else self.urg


def _i(id, dept, urg, cue, *, en, en2, ta=None, hi=None, te=None, mixed=None, amb=False):
    texts = {"en": en, "en2": en2}
    for k, v in (("ta", ta), ("hi", hi), ("te", te), ("mixed", mixed)):
        if v:
            texts[k] = v
    return Issue(id, dept, urg, cue, texts, amb)


ISSUES = [
    # ---------------- WATER ----------------
    _i("w1", "water", lambda n: "high" if n >= 4 else "medium", "no water supply for {n} days",
       en="There has been no water supply in {area} for {n} days.",
       en2="Our street in {area} has had zero water supply for {n} days now.",
       ta="{area} பகுதியில் {n} நாட்களாக குடிநீர் வரவில்லை.",
       hi="{area} में {n} दिनों से पानी की आपूर्ति नहीं हो रही है।",
       te="{area} లో {n} రోజులుగా నీటి సరఫరా లేదు.",
       mixed="{area} la {n} days ah water supply illa, please fix pannunga."),
    _i("w2", "water", "medium", "dirty, foul-smelling drinking water",
       en="Drinking water in {area} is muddy and smells bad.",
       en2="Tap water at {area} is dirty and has a foul smell.",
       ta="{area} பகுதியில் குடிநீர் கலங்கலாகவும் துர்நாற்றத்துடனும் வருகிறது.",
       hi="{area} में पीने का पानी गंदा है और उसमें बदबू आ रही है।",
       te="{area} లో తాగునీరు మురికిగా ఉంది, దుర్వాసన వస్తోంది.",
       mixed="{area} la drinking water romba muddy ah irukku, smell um varudhu."),
    _i("w3", "water", "medium", "main pipeline leaking onto the road",
       en="A main pipeline is leaking on {street} in {area} and water is flowing onto the road.",
       en2="Burst water main near {street}, {area}; water is wasting on the road.",
       ta="{area} பகுதியில் {street} அருகே பிரதான குழாய் உடைந்து தண்ணீர் சாலையில் ஓடுகிறது.",
       hi="{area} में {street} पर मुख्य पाइपलाइन लीक हो रही है और पानी सड़क पर बह रहा है।",
       te="{area} లో {street} వద్ద ప్రధాన పైపులైన్ లీక్ అవుతోంది, నీరు రోడ్డుపై ప్రవహిస్తోంది.",
       mixed="{street}, {area} la main pipeline leak aagi water road la odudhu."),
    _i("w4", "water", "low", "request for a new public tap",
       en="Request to install a new public tap near the {area} bus stop.",
       en2="Kindly set up a community water tap at the {area} bus stop.",
       ta="{area} பேருந்து நிறுத்தம் அருகே புதிய பொதுக் குழாய் அமைக்க வேண்டுகிறேன்.",
       hi="{area} बस स्टॉप के पास नया सार्वजनिक नल लगाने का अनुरोध है।",
       te="{area} బస్ స్టాప్ దగ్గర కొత్త పబ్లిక్ ట్యాప్ ఏర్పాటు చేయమని కోరుతున్నాను.",
       mixed="{area} bus stop pakkathula oru new public tap podunga please."),
    # ---------------- ROADS ----------------
    _i("r1", "roads", "high", "deep pothole causing accidents",
       en="A large pothole on {street} in {area} has caused accidents.",
       en2="A deep pothole on {street}, {area} is causing accidents.",
       ta="{area} பகுதியில் {street} சாலையில் பெரிய பள்ளம் உள்ளதால் விபத்துகள் நடந்துள்ளன.",
       hi="{area} में {street} पर बड़ा गड्ढा है जिससे दुर्घटनाएं हो चुकी हैं।",
       te="{area} లో {street} రోడ్డుపై పెద్ద గుంత ఉంది, ప్రమాదాలు జరిగాయి.",
       mixed="{street}, {area} la periya pothole irukku, already accidents aayiduchu."),
    _i("r2", "roads", "medium", "rain-damaged road needs relaying",
       en="The road in {area} is damaged after the rain, please relay it.",
       en2="{area} road got badly damaged after heavy rain and needs repair.",
       ta="மழைக்குப் பிறகு {area} சாலை சேதமடைந்துள்ளது, தயவுசெய்து சீரமைக்கவும்.",
       hi="बारिश के बाद {area} की सड़क खराब हो गई है, कृपया मरम्मत करें।",
       te="వర్షం తర్వాత {area} రోడ్డు దెబ్బతింది, దయచేసి మరమ్మతు చేయండి.",
       mixed="Rain ku apram {area} road romba damage, please relay pannunga."),
    _i("r3", "roads", "low", "request for a speed breaker near school",
       en="Request for a speed breaker near the school in {area}.",
       en2="Please build a speed breaker in front of the school at {area}.",
       ta="{area} பள்ளி அருகே வேகத்தடை அமைக்க வேண்டுகிறேன்.",
       hi="{area} में स्कूल के पास स्पीड ब्रेकर लगाने का अनुरोध है।",
       te="{area} లో స్కూల్ దగ్గర స్పీడ్ బ్రేకర్ ఏర్పాటు చేయమని కోరుతున్నాను.",
       mixed="{area} school pakkathula speed breaker venum."),
    # ---------------- ELECTRICITY ----------------
    _i("e1", "electricity", "high", "live wire fallen, children nearby",
       en="A live wire has fallen on the road in {area} and children play nearby.",
       en2="A fallen live electric wire is lying on the road at {area} near where children play.",
       ta="{area} பகுதியில் மின்கம்பி அறுந்து சாலையில் விழுந்துள்ளது, குழந்தைகள் அருகில் விளையாடுகிறார்கள்.",
       hi="{area} में बिजली का तार सड़क पर गिरा है, पास में बच्चे खेल रहे हैं।",
       te="{area} లో కరెంటు తీగ రోడ్డుపై పడింది, దగ్గరలో పిల్లలు ఆడుకుంటున్నారు.",
       mixed="{area} la current wire road la vizhundhuduchu, pasanga pakkathula vilayadraanga."),
    _i("e2", "electricity", "medium", "recurring evening power cuts",
       en="Frequent power cuts in {area} every evening.",
       en2="Power cuts happen again and again every evening in {area}.",
       ta="{area} பகுதியில் தினமும் மாலை அடிக்கடி மின்வெட்டு ஏற்படுகிறது.",
       hi="{area} में हर शाम बार-बार बिजली कटौती होती है।",
       te="{area} లో ప్రతి సాయంత్రం తరచుగా కరెంటు కోతలు ఉన్నాయి.",
       mixed="{area} la daily evening power cut aaguthu, romba problem."),
    _i("e3", "electricity", "high", "transformer sparking and making loud noise",
       en="The transformer in {area} is making loud noises and sparking.",
       en2="The {area} transformer is sparking and making a loud noise.",
       ta="{area} மின்மாற்றி பெரும் சத்தத்துடன் தீப்பொறி வருகிறது.",
       hi="{area} में ट्रांसफॉर्मर से तेज आवाज और चिंगारी निकल रही है।",
       te="{area} లో ట్రాన్స్‌ఫార్మర్ పెద్ద శబ్దంతో నిప్పురవ్వలు వస్తున్నాయి.",
       mixed="{area} transformer la sparking aagi periya sound varudhu."),
    _i("e4", "electricity", "low", "streetlight not working",
       en="The streetlight near the {area} park is not working.",
       en2="The streetlight beside the {area} park is out.",
       ta="{area} பூங்கா அருகே தெருவிளக்கு எரியவில்லை.",
       hi="{area} पार्क के पास स्ट्रीट लाइट काम नहीं कर रही है।",
       te="{area} పార్క్ దగ్గర వీధి దీపం వెలగడం లేదు.",
       mixed="{area} park pakkathula street light work aagala."),
    # ---------------- SANITATION ----------------
    _i("s1", "sanitation", lambda n: "medium" if n >= 4 else "low", "garbage uncollected for {n} days",
       en="Garbage has not been collected in {area} for {n} days.",
       en2="Waste has not been picked up in {area} for {n} days.",
       ta="{area} பகுதியில் {n} நாட்களாக குப்பை அள்ளப்படவில்லை.",
       hi="{area} में {n} दिनों से कचरा नहीं उठाया गया है।",
       te="{area} లో {n} రోజులుగా చెత్త తీసుకెళ్లడం లేదు.",
       mixed="{area} la {n} days ah garbage collect pannala."),
    _i("s2", "sanitation", "high", "sewage overflow, health risk",
       en="Sewage is overflowing onto the street in {area}, a serious health risk.",
       en2="Sewage is flooding the street at {area} and is a health hazard.",
       ta="{area} பகுதியில் கழிவுநீர் தெருவில் பெருக்கெடுத்து ஓடுகிறது, சுகாதார பாதிப்பு ஏற்படும்.",
       hi="{area} में सीवर का पानी सड़क पर बह रहा है, स्वास्थ्य को खतरा है।",
       te="{area} లో మురుగునీరు వీధిలో పొంగిపొర్లుతోంది, ఆరోగ్య ప్రమాదం ఉంది.",
       mixed="{area} la sewage overflow aagi street la odudhu, health risk irukku."),
    _i("s3", "sanitation", "low", "request for more dustbins",
       en="Request for additional dustbins in the {area} market.",
       en2="More dustbins are needed at the {area} market.",
       ta="{area} சந்தையில் கூடுதல் குப்பைத் தொட்டிகள் வைக்க வேண்டுகிறேன்.",
       hi="{area} बाजार में और कूड़ेदान लगाने का अनुरोध है।",
       te="{area} మార్కెట్‌లో మరిన్ని చెత్త డబ్బాలు ఏర్పాటు చేయమని కోరుతున్నాను.",
       mixed="{area} market la innum dustbins vaikkanum."),
    # ---------------- HEALTH ----------------
    _i("h1", "health", "high", "dengue risk from stagnant water",
       en="Dengue cases are rising in {area}; stagnant water is breeding mosquitoes.",
       en2="Dengue is spreading in {area} because of stagnant water and mosquitoes.",
       ta="{area} பகுதியில் தேங்கிய நீரால் கொசு பெருகி டெங்கு பாதிப்பு அதிகரிக்கிறது.",
       hi="{area} में जमा पानी से मच्छर पनप रहे हैं और डेंगू के मामले बढ़ रहे हैं।",
       te="{area} లో నిలిచిన నీటితో దోమలు పెరిగి డెంగ్యూ కేసులు పెరుగుతున్నాయి.",
       mixed="{area} la stagnant water nala mosquito athigam, dengue cases increase aaguthu."),
    _i("h2", "health", "medium", "no doctor at primary health centre",
       en="The primary health centre in {area} has no doctor available.",
       en2="No doctor is available at the {area} primary health centre.",
       ta="{area} ஆரம்ப சுகாதார நிலையத்தில் மருத்துவர் இல்லை.",
       hi="{area} के प्राथमिक स्वास्थ्य केंद्र में कोई डॉक्टर उपलब्ध नहीं है।",
       te="{area} ప్రాథమిక ఆరోగ్య కేంద్రంలో డాక్టర్ అందుబాటులో లేరు.",
       mixed="{area} PHC la doctor illa, patients romba suffer panraanga."),
    _i("h3", "health", "high", "ambulance did not reach emergency patient",
       en="An ambulance did not arrive for an emergency patient in {area}.",
       en2="An ambulance never reached the emergency patient in {area}.",
       ta="{area} பகுதியில் அவசர நோயாளிக்கு ஆம்புலன்ஸ் வரவில்லை.",
       hi="{area} में आपातकालीन मरीज के लिए एम्बुलेंस नहीं पहुंची।",
       te="{area} లో అత్యవసర రోగికి అంబులెన్స్ రాలేదు.",
       mixed="{area} la emergency patient ku ambulance varala."),
    _i("h4", "health", "low", "request for a free health camp",
       en="Request for a free health camp in {area}.",
       en2="Please organise a free medical camp in {area}.",
       ta="{area} பகுதியில் இலவச மருத்துவ முகாம் நடத்த வேண்டுகிறேன்.",
       hi="{area} में मुफ्त स्वास्थ्य शिविर लगाने का अनुरोध है।",
       te="{area} లో ఉచిత వైద్య శిబిరం నిర్వహించమని కోరుతున్నాను.",
       mixed="{area} la free health camp nadathunga please."),
    # ---------------- POLICE ----------------
    _i("p1", "police", "high", "repeated chain snatching at night",
       en="Chain snatching incidents keep happening at night in {area}.",
       en2="Repeated chain snatching at night in {area}.",
       ta="{area} பகுதியில் இரவில் செயின் பறிப்பு சம்பவங்கள் மீண்டும் நடக்கின்றன.",
       hi="{area} में रात के समय चेन स्नैचिंग की घटनाएं बार-बार हो रही हैं।",
       te="{area} లో రాత్రిపూట గొలుసు దొంగతనాలు పదేపదే జరుగుతున్నాయి.",
       mixed="{area} la night time la chain snatching thirumba thirumba nadakkudhu."),
    _i("p2", "police", "high", "women harassed near bus stand",
       en="A group of drunk men is harassing women near the {area} bus stand.",
       en2="Drunk men are harassing women near the {area} bus stand.",
       ta="{area} பேருந்து நிலையம் அருகே குடிபோதையில் சிலர் பெண்களை தொந்தரவு செய்கிறார்கள்.",
       hi="{area} बस स्टैंड के पास शराब पीकर कुछ लोग महिलाओं को परेशान कर रहे हैं।",
       te="{area} బస్ స్టాండ్ దగ్గర తాగిన వ్యక్తులు మహిళలను వేధిస్తున్నారు.",
       mixed="{area} bus stand pakkathula drunk guys women ah harass panraanga."),
    _i("p3", "police", "low", "late-night loudspeaker noise",
       en="A loudspeaker is played very loudly late at night in {area}.",
       en2="Loud speakers are played late at night in {area}, disturbing residents.",
       ta="{area} பகுதியில் இரவு நேரத்தில் ஒலிபெருக்கி சத்தம் தொந்தரவாக உள்ளது.",
       hi="{area} में रात को तेज लाउडस्पीकर बजाया जा रहा है।",
       te="{area} లో రాత్రి సమయంలో లౌడ్‌స్పీకర్ శబ్దం ఇబ్బంది కలిగిస్తోంది.",
       mixed="{area} la night loudspeaker romba disturb panrdhu."),
    _i("p4", "police", "low", "illegal parking blocking road",
       en="Illegal parking is blocking the road in {area}.",
       en2="Illegally parked vehicles are blocking the road in {area}.",
       ta="{area} பகுதியில் சட்டவிரோத வாகன நிறுத்தத்தால் சாலை அடைபடுகிறது.",
       hi="{area} में गलत पार्किंग से सड़क जाम हो रही है।",
       te="{area} లో అక్రమ పార్కింగ్ వల్ల రోడ్డు నిలిచిపోతోంది.",
       mixed="{area} la illegal parking nala road block aaguthu."),
    # ---------------- AMBIGUOUS (span two departments) ----------------
    _i("amb1", "water", "high", "sewage mixing with drinking water",
       en="Sewage is mixing with the drinking water supply in {area}, people are falling sick.",
       en2="Drains are leaking into our drinking water in {area} and residents are getting ill.",
       hi="{area} में सीवर का पानी पीने के पानी में मिल रहा है, लोग बीमार पड़ रहे हैं।",
       mixed="{area} la sewage water drinking water oda kalandhu varudhu, makkal sick aaguraanga.", amb=True),
    _i("amb2", "sanitation", "medium", "uncollected garbage breeding mosquitoes",
       en="Uncollected garbage in {area} is breeding mosquitoes and flies.",
       en2="Piles of rubbish in {area} are attracting mosquitoes and flies.",
       hi="{area} में कचरा न उठने से मच्छर और मक्खियां बढ़ गई हैं।",
       mixed="{area} la garbage collect pannama mosquito um flies um athigam aayiduchu.", amb=True),
    _i("amb3", "police", "medium", "dark streets, women feel unsafe",
       en="Streetlights are off in {area} and women feel unsafe walking at night.",
       en2="It is pitch dark at night in {area} and women are afraid to walk alone.",
       hi="{area} में स्ट्रीट लाइट बंद है और रात में महिलाएं असुरक्षित महसूस करती हैं।",
       mixed="{area} la street light illama night la ponnunga walk panna payama irukku.", amb=True),
    _i("amb4", "roads", "medium", "road dug up for sewer line, left open",
       en="The road in {area} was dug up for a sewage line and left open, vehicles are getting stuck.",
       en2="A trench dug for the sewer line in {area} was never filled and vehicles get stuck.",
       hi="{area} में सीवर लाइन के लिए सड़क खोदकर खुली छोड़ दी गई है, गाड़ियां फंस रही हैं।",
       mixed="{area} la sewage line ku road thonditu appadiye vitturukkanga, vandi maatikkudhu.", amb=True),
]
ISSUE_BY_ID = {i.id: i for i in ISSUES}

OPENERS = {
    "en": ["", "Sir/Madam, ", "Respected officer, ", "Complaint: "],
    "ta": ["", "ஐயா, ", "வணக்கம், "],
    "hi": ["", "महोदय, ", "नमस्कार, "],
    "te": ["", "అయ్యా, ", "నమస్కారం, "],
    "mixed": ["", "Sir, ", "Madam, "],
}
URGENT_SUFFIX = {
    "en": ["Please act immediately.", "This is an emergency.", "Urgent action needed."],
    "ta": ["உடனடியாக நடவடிக்கை எடுக்கவும்."], "hi": ["कृपया तुरंत कार्रवाई करें।"],
    "te": ["దయచేసి వెంటనే చర్య తీసుకోండి."], "mixed": ["Immediate ah action edunga."],
}
POLITE_SUFFIX = {
    "en": ["Kindly look into this.", "Thank you."], "ta": ["நன்றி."], "hi": ["धन्यवाद।"],
    "te": ["ధన్యవాదాలు."], "mixed": ["Thank you sir."],
}
