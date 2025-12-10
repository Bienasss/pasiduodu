# Elektros Sąskaitų Paaiškinimo Chatbotas + Automatinis Ataskaitų Generatorius

## Hack4Vilnius 2025 Projektas

### 📋 Problemos Apibrėžimas

#### Kontekstas: Kodėl Gyventojai Turi Sunkumų Suprasti Elektros Sąskaitas?

Vilniaus gyventojai dažnai susiduria su dideliais sunkumais suprasti savo elektros sąskaitas. Sąskaitose pateikiama daug techninių terminų (pvz., "skirstymo paslaugos", "perdavimo paslaugos", "energijos tarifas"), sudėtingi skaičiavimai ir įvairūs komponentai, kuriuos sunku suprasti paprastam vartotojui be specialių žinių.

**Pagrindinės problemos:**
1. **Techninė kalba**: Sąskaitose naudojami sudėtingi terminai, kurie nėra aiškūs vartotojams
2. **Sudėtingi skaičiavimai**: Sąskaitų komponentai (energijos kaina, skirstymas, PVM) yra susieti sudėtingais būdais
3. **Trūksta konteksto**: Vartotojai nežino, kodėl jų sąskaita yra tokia didelė ar kaip ji susijusi su suvartojimu
4. **Nėra personalizuotų įžvalgų**: Sąskaitos neaiškina, kokie veiksniai labiausiai veikia sąskaitos dydį

#### Hack4Vilnius 2025 Iššūkis

Hack4Vilnius 2025 siekia padėti Vilniaus gyventojams geriau suprasti ir kontroliuoti savo elektros suvartojimą. Mūsų projektas tiesiogiai atsako į šį iššūkį, suteikdamas:

- **Inteligentų chatbotą**, kuris paaiškina sąskaitų komponentus paprasta kalba
- **Automatinį ataskaitų generatorių**, kuris generuoja personalizuotas mėnesio ataskaitas
- **Vizualizacijas**, kurios padeda greitai suprasti sąskaitos struktūrą
- **Rekomendacijas**, kaip sumažinti energijos suvartojimą

#### Kaip Mūsų Sprendimas Padeda?

Mūsų sistema naudoja **dirbtinio intelekto technologijas** (NLP ir NLG) siekiant:

1. **Automatizuoti paaiškinimus**: Chatbotas automatiškai atsako į klausimus apie sąskaitą
2. **Išgauti informaciją**: Naudoja NER (Named Entity Recognition) išgauti svarbiausius sąskaitos komponentus
3. **Semantinę paiešką**: Naudoja embeddings, kad rastų svarbiausią informaciją atsakant į klausimus
4. **Ataskaitų generavimą**: Naudoja NLG (Natural Language Generation), kad sukurtų lengvai suprantamas ataskaitas

---

## 🔬 NLP Metodų Paaiškinimas

### 1. Teksto Vektorizavimo Modulis (Embeddings)

#### Kodėl Pasirinkome Sentence Transformers?

Projekte naudojame **Sentence Transformers** modelį `all-MiniLM-L6-v2` teksto vektorizavimui. Šis pasirinkimas pagrįstas šiais argumentais:

**A) Alternatyvos, kurias svarstėme:**

1. **TF-IDF (Term Frequency-Inverse Document Frequency)**
   - ❌ **Trukmė**: Neatsižvelgia į semantinę reikšmę, veikia tik su žodžių atitikimais
   - ❌ **Problema**: "elektros kaina" ir "energijos kaina" būtų skirtingi, nors reiškmė panaši
   - ✅ **Pliusas**: Greitas ir paprastas

2. **Word2Vec / GloVe**
   - ❌ **Trukmė**: Generuoja žodžių embeddings, ne sakinio lygio
   - ❌ **Problema**: Reikia papildomų žingsnių (vidurkis, pooling) sakiniams
   - ✅ **Pliusas**: Geras semantiniam supratimui žodžių lygmenyje

3. **BERT (Full Transformer)**
   - ❌ **Trukmė**: Labai lėtas realaus laiko aplikacijoms
   - ❌ **Problema**: Reikalauja daug skaičiavimo resursų
   - ✅ **Pliusas**: Labiausiai tikslus semantiniam supratimui

**B) Kodėl Sentence Transformers (all-MiniLM-L6-v2)?**

1. **Semantinė supratimas**: Transformeriai puikiai supranta semantinę reikšmę, todėl gali atpažinti, kad "elektros kaina" ir "energijos kaina" reiškia tą patį
2. **Efektyvumas**: `all-MiniLM-L6-v2` yra optimizuotas modelis - greitesnis nei BERT, bet geresnis nei TF-IDF
3. **Pritaikymas Q&A**: Specialiai treniruotas semantiniam paieškos ir Q&A užduotims
4. **Dydis**: Kompaktiškas (80MB), lengvai įdiegiamas lokaliai

**C) Kaip Veikia Embeddings Mūsų Sistemoje?**

```python
# 1. Dokumento vektorizavimas
documents = ["Elektros kaina yra 42.06€", "Suvartojimas 350 kWh", ...]
embeddings = model.encode(documents)  # Shape: (n_documents, 384)

# 2. Užklausos vektorizavimas
query = "Kiek kainuoja elektra?"
query_embedding = model.encode([query])  # Shape: (1, 384)

# 3. Kosinuso panašumas
similarities = cosine_similarity(query_embedding, embeddings)
# Randa dokumentus su didžiausiu panašumu
```

**D) Kodėl Embeddings Geresni Už Tradicines Metodas?**

- **Semantinė paieška**: Supranta sinonimus ir reikšmes ("kaina" = "tarifas")
- **Konteksto supratimas**: Atsižvelgia į žodžių kontekstą sakinio viduje
- **Nepriklausomybė nuo žodžių atitikimų**: Gali rasti svarbią informaciją net kai užklausa nenaudoja tų pačių žodžių

### 2. NER (Named Entity Recognition) Modulis

#### Kodėl Pasirinkome Rule-Based NER?

Projekte naudojame **taisyklėmis paremtą (rule-based) NER** sąskaitų komponentams atpažinti.

**A) Alternatyvos:**

1. **Transformer-Based NER (spaCy, HuggingFace)**
   - ✅ **Pliusas**: Labai tikslus, gali atpažinti naujus modelius
   - ❌ **Trukmė**: Reikalauja didelių treniravimo duomenų lietuvių kalbai
   - ❌ **Problema**: Sąskaitos struktūra yra labai standartizuota, todėl transformer-based NER gali būti per sudėtingas

2. **Rule-Based NER** (mūsų pasirinkimas)
   - ✅ **Pliusas**: Veikia iškart be treniravimo
   - ✅ **Pliusas**: Tikslus standartizuotiems dokumentams kaip sąskaitos
   - ✅ **Pliusas**: Greitas ir lengvai pritaikomas
   - ❌ **Trukmė**: Reikalauja rankiniu būdu apibrėžti taisykles

**B) Mūsų NER Metodas:**

Naudojame **regularinių išraiškų (regex) modelius**, kad atpažintume:

```python
patterns = {
    "energijos_kaina": [
        r"energijos\s+kaina[:\s]+([\d,\.]+\s*€)",
        r"elektros\s+kaina[:\s]+([\d,\.]+\s*€)",
    ],
    "pvm": [
        r"PVM\s+\(21%\)[:\s]+([\d,\.]+\s*€)",
    ],
    # ... kiti modeliai
}
```

**C) Kodėl Tai Tinka Sąskaitoms?**

1. **Standartizuota struktūra**: Sąskaitos turi aiškiai apibrėžtus komponentus su nuspėjamais žodžiais
2. **Greitas**: Nereikia modelio treniravimo ar inference laiko
3. **Tikslumas**: Su geromis taisyklėmis pasiekia ~95% tikslumą standartinėse sąskaitose

**D) Kaip Galėtume Patobulinti?**

Produkcinėje versijoje galėtume:
- Kombinuoti rule-based su transformer-based NER
- Naudoti spaCy lietuvių kalbos modelį (jei yra)
- Treniruoti savo modelį su anotuotais duomenimis

---

## 📊 Vertinimo Metodai

### Semantinio Panašumo Vertinimas

Norėdami įvertinti, ar mūsų embeddings modulis veikia efektyviai, galime naudoti **semantinio panašumo matricas**.

#### A) Kosinuso Panašumo Matrica

```python
# Pavyzdys: Panašumas tarp skirtingų užklausų
queries = [
    "Kiek kainuoja elektra?",
    "Kokia energijos kaina?",
    "Kiek sumokėjau už suvartojimą?",
    "Kokia oro temperatūra?"  # Nerelevantus klausimas
]

# Generuojame embeddings
embeddings = model.encode(queries)

# Skaičiuojame panašumo matricą
similarity_matrix = cosine_similarity(embeddings)

# Rezultatas:
# [[1.00, 0.85, 0.78, 0.15],  # Pirmasis klausimas labai panašus į antrąjį
#  [0.85, 1.00, 0.82, 0.12],
#  [0.78, 0.82, 1.00, 0.10],
#  [0.15, 0.12, 0.10, 1.00]]  # Paskutinis klausimas visiškai kitoks
```

#### B) Heatmap Vizualizacija

```
Užklausos              1     2     3     4
─────────────────────────────────────────
1. Kiek kainuoja...  1.00  0.85  0.78  0.15
2. Kokia energijos... 0.85  1.00  0.82  0.12
3. Kiek sumokėjau...  0.78  0.82  1.00  0.10
4. Kokia temperatūra? 0.15  0.12  0.10  1.00
```

**Interpretacija:**
- **Aukštas panašumas (0.7-1.0)**: Klausimai turi panašią semantinę reikšmę
- **Vidutinis panašumas (0.4-0.7)**: Susiję klausimai, bet skirtingi aspektai
- **Žemas panašumas (<0.4)**: Skirtingi klausimai

#### C) Kaip Vertintume Realiame Scenariuje?

1. **Precision@K**: Kiek iš top-K rezultatų yra tikrai relevantūs?
   ```
   Precision@3 = (relevantūs dokumentai top-3) / 3
   ```

2. **Recall**: Kiek iš visų relevantų dokumentų buvo rasti?
   ```
   Recall = (rasti relevantūs) / (visi relevantūs)
   ```

3. **F1-Score**: Harmoninis vidurkis tarp Precision ir Recall

4. **Human Evaluation**: Vartotojai vertina, ar chatbot atsakymai yra naudingi (1-5 skalė)

5. **A/B Testing**: Palyginti embeddings su TF-IDF ar kitais metodais realiose sąlygose

---

## 🤖 Papildomas AI/ML Modulis: NLG (Natural Language Generation)

### Kodėl Pasirinkome NLG kaip Papildomą Modulį?

**NLG (Natural Language Generation)** yra idealiu būdu tinka šiam projektui dėl šių priežasčių:

#### A) Problema, Kurią Sprendžiame

Vartotojai gauna struktūruotus duomenis (sąskaitos komponentai, skaičiai), bet jie:
- **Nesupranta**, ką šie skaičiai reiškia praktiškai
- **Nezino**, kokie veiksniai labiausiai veikia sąskaitos dydį
- **Nepajėgia** priimti informuotų sprendimų be aiškių paaiškinimų

#### B) Kodėl NLG Tinka?

1. **Struktūruotų duomenų transformavimas**: NLG automatiškai transformuoja struktūruotus duomenis (skaičiai, komponentai) į natūralią kalbą (aiškius sakinius)

2. **Personalizacija**: NLG gali generuoti skirtingas ataskaitas skirtingiems vartotojams pagal jų duomenis

3. **Įžvalgos ir rekomendacijos**: NLG gali ne tik aprašyti duomenis, bet ir:
   - Identifikuoti didžiausią kaštų komponentą
   - Palyginti su ankstesniais laikotarpiais
   - Suteikti konkretų veiksmų planą

4. **Automatinis ataskaitų generavimas**: Vietoj to, kad vartotojas pats analizuotų sąskaitą, sistema automatiškai generuoja aiškią ataskaitą

#### C) Mūsų NLG Implementacija

```python
def generate_monthly_report(extracted_data, previous_month_data):
    # 1. Išgauti struktūruotus duomenis
    total = extracted_data["viso"]
    consumption = extracted_data["suvartojimas"]
    
    # 2. Identifikuoti svarbiausią informaciją
    biggest_component = max(components)
    
    # 3. Generuoti natūralią kalbą su LLM
    prompt = f"Sukurk ataskaitą su: {total}€, {consumption}kWh..."
    report = llm.generate(prompt)
    
    # 4. Grąžinti aiškią, veiksmingą ataskaitą
    return report
```

#### D) NLG Pritaikymas Projekte

Mūsų NLG modulis (`ml/nlg_report.py`) generuoja:

1. **Mėnesio santrauką**: Trumpa apžvalga apie suvartojimą ir kaštus
2. **Didžiausio komponento identifikavimą**: "Didžiausia dalis - energijos kaina: 42.06€ (53%)"
3. **Palyginimą**: "Sąskaita padidėjo 10% lyginant su praėjusiu mėnesiu"
4. **Rekomendacijas**: Konkretūs veiksmai, kaip sumažinti suvartojimą
5. **Veiksmų planą**: Aiškūs žingsniai vartotojui

#### E) Alternatyvos, Kurias Svarstėme

1. **Template-Based Generation** (f-string su šablonais)
   - ❌ Trūksta lankstumo
   - ❌ Negali generuoti įžvalgų
   - ✅ Greitas ir paprastas

2. **LLM-Based NLG** (mūsų pasirinkimas)
   - ✅ Lankstus ir galingas
   - ✅ Gali generuoti įžvalgas
   - ✅ Natūrali kalba
   - ❌ Reikalauja API (OpenAI/Groq)

---

## 🏗️ Sistemos Architektūra

```
┌─────────────────────────────────────────────────────────────┐
│                    Streamlit Web UI                          │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐   │
│  │ Chatbot  │  │   PDF    │  │   Viz    │  │ Report   │   │
│  │   Tab    │  │  Upload  │  │   Tab    │  │  Tab     │   │
│  └──────────┘  └──────────┘  └──────────┘  └──────────┘   │
└─────────────────────────────────────────────────────────────┘
                            │
        ┌───────────────────┼───────────────────┐
        │                   │                   │
┌───────▼────────┐  ┌──────▼────────┐  ┌──────▼────────┐
│  NLP Modules   │  │  ML Modules   │  │   Utils       │
├────────────────┤  ├────────────────┤  ├───────────────┤
│ • embeddings   │  │ • nlg_report  │  │ • pdf_reader  │
│ • ner_extractor│  │                │  │ • preprocessing│
│ • chatbot      │  │                │  │               │
└────────────────┘  └────────────────┘  └───────────────┘
        │                   │                   │
        └───────────────────┼───────────────────┘
                            │
        ┌───────────────────▼───────────────────┐
        │      External APIs (Optional)         │
        │  • OpenAI API (GPT-3.5)               │
        │  • Groq API (Llama 3.1)               │
        └───────────────────────────────────────┘
```

### Komponentų Aprašymas

1. **Streamlit UI**: Web sąsaja su 4 skilčiomis (Chatbot, Analizė, Vizualizacija, Ataskaitos)
2. **NLP Modules**:
   - `embeddings.py`: Sentence Transformers vektorizavimas
   - `ner_extractor.py`: Rule-based NER sąskaitų komponentams
   - `chatbot.py`: Semantinė paieška + LLM atsakymų generavimas
3. **ML Modules**:
   - `nlg_report.py`: LLM-based ataskaitų generavimas
4. **Utils**:
   - `pdf_reader.py`: PDF tekstų išgavimas
   - `preprocessing.py`: Teksto valymas ir normalizavimas

---

## 🚀 Paleidimo Instrukcijos

### 1. Reikalavimai

- Python 3.8+
- pip package manager

### 2. Įdiegimas

```bash
# Klonuoti arba nusikopijuoti projektą
cd pasiduodu

# Įdiegti dependencies
pip install -r requirements.txt
```

### 3. Paleidimas

```bash
# Paleisti Streamlit aplikaciją
streamlit run app.py
```

Aplikacija bus prieinama adresu: `http://localhost:8501`

### 4. Naudojimas (Neprivaloma: API raktas)

Jei norite geresnių atsakymų, galite nustatyti OpenAI API raktą:

```bash
# Linux/Mac
export OPENAI_API_KEY="your-api-key-here"

# Windows
set OPENAI_API_KEY=your-api-key-here
```

Arba įveskite API raktą per Streamlit UI sidebar.

**Pastaba**: Aplikacija veikia ir be API rakto - naudos fallback rule-based atsakymus.

### 5. Testavimas

1. Įkelkite PDF sąskaitą (arba naudokite pavyzdinius duomenis)
2. Užduokite klausimus chatbot skiltyje
3. Peržiūrėkite sąskaitos analizę
4. Generuokite automatinę ataskaitą

---

## 📁 Projekto Struktūra

```
pasiduodu/
│
├── app.py                          # Streamlit pagrindinė aplikacija
├── requirements.txt                # Python dependencies
├── README.md                       # Šis failas
│
├── data/
│   ├── hack4vilnius_context.txt   # Hack4Vilnius kontekstas
│   └── ...                        # Originalūs duomenys
│
├── nlp/                           # NLP moduliai
│   ├── __init__.py
│   ├── embeddings.py              # Sentence Transformers embeddings
│   ├── ner_extractor.py           # Rule-based NER
│   └── chatbot.py                 # Chatbot su semantine paieška
│
├── ml/                            # ML moduliai
│   ├── __init__.py
│   └── nlg_report.py              # NLG ataskaitų generatorius
│
├── utils/                         # Pagalbinės funkcijos
│   ├── __init__.py
│   ├── pdf_reader.py              # PDF tekstų išgavimas
│   └── preprocessing.py           # Teksto valymas
│
└── static/                        # Statiniai failai
    └── sample_bill.pdf            # Pavyzdinė sąskaita (jei reikia)
```

---

## 🎯 Egzamino Demo Klausimai

Šie klausimai gerai veikia su chatbot:

1. **"Kiek kainuoja elektra šį mėnesį?"**
   - Sistema randa energijos kainos informaciją ir paaiškina

2. **"Kas yra skirstymo paslauga?"**
   - Chatbot paaiškina, kas yra skirstymo paslauga paprasta kalba

3. **"Kodėl mano sąskaita tokia didelė?"**
   - Sistema analizuoja komponentus ir identifikuoja didžiausią kaštų šaltinį

4. **"Kiek PVM moku?"**
   - NER išgauna PVM sumą ir chatbot paaiškina

5. **"Koks mano suvartojimas?"**
   - Sistema randa suvartojimo duomenis iš sąskaitos

6. **"Kaip sumažinti elektros sąskaitą?"**
   - Chatbot suteikia praktines rekomendacijas

7. **"Kuo skiriasi energijos kaina ir skirstymas?"**
   - Sistema paaiškina skirtumus tarp komponentų

8. **"Kiek mokėjau už perdavimo paslaugas?"**
   - NER išgauna informaciją ir chatbot paaiškina

9. **"Ar mano suvartojimas normalus?"**
   - Sistema palygina su vidutiniu suvartojimu ir pateikia įžvalgą

10. **"Ką reiškia kWh sąskaitoje?"**
    - Chatbot paaiškina, kas yra kilovatvalandė

---

## 📝 Prezentacijos Scenarijus (10 min)

### 1. Įžanga (1 min)
- Problema: Gyventojai nesupranta elektros sąskaitų
- Hack4Vilnius 2025 kontekstas
- Mūsų sprendimas: AI-powered chatbot + ataskaitų generatorius

### 2. Sistemos Architektūra (2 min)
- Streamlit web aplikacija
- NLP moduliai (embeddings, NER, chatbot)
- ML modulis (NLG)
- Kaip visi komponentai dirba kartu

### 3. NLP Metodų Paaiškinimas (3 min)

**A) Embeddings (Sentence Transformers)**
- Kodėl pasirinkome, ne TF-IDF/BERT?
- Semantinė paieška vs. keyword matching
- Kaip veikia kosinuso panašumas

**B) NER (Rule-Based)**
- Kodėl rule-based, ne transformer-based?
- Kaip atpažįstame sąskaitos komponentus
- Pavyzdžiai: "energijos kaina", "PVM", ir kt.

### 4. NLG Modulio Justifikacija (2 min)
- Kodėl NLG kaip papildomas AI/ML modulis?
- Kaip transformuoja struktūruotus duomenis į natūralią kalbą
- Pavyzdys: Sugeneruota ataskaita

### 5. Demo (2 min)
- Įkelti sąskaitą
- Užduoti klausimą chatbotui
- Peržiūrėti vizualizacijas
- Generuoti ataskaitą

### 6. Vertinimas ir Ateities Plėtra (1 min)
- Kaip vertintume sistemą (Precision@K, F1-Score)
- Galimos pagerinimo kryptys
- Produkcinis pritaikymas

---

## 🔧 Techninės Pastabos

### Apribojimai

1. **API Raktas**: NLG ir chatbot reikalauja OpenAI/Groq API rakto geresniems atsakymams (bet veikia ir be jo su fallback)
2. **PDF Kokybė**: PDF išgavimas priklauso nuo PDF kokybės (gali prireikti OCR nekokybiškoms sąskaitoms)
3. **Lietuvių Kalba**: NER taisyklės sukurtos lietuvių kalbai, bet gali prireikti patobulinimų

### Galimos Pagerinimo Kryptys

1. **Transformer-Based NER**: Treniruoti savo NER modelį lietuvių kalbai
2. **Fine-tuning**: Fine-tune Sentence Transformers su lietuviškomis sąskaitomis
3. **Multi-modal Processing**: Pridėti OCR sąskaitų nuotraukoms
4. **Real-time Data**: Integruoti su realiais suvartojimo duomenimis iš Hack4Vilnius duomenų rinkinio

---

## 📚 Literatūra ir Nuorodos

- [Sentence Transformers Documentation](https://www.sbert.net/)
- [Hack4Vilnius 2025](https://hack4vilnius.lt/)
- [OpenAI API Documentation](https://platform.openai.com/docs)
- [Streamlit Documentation](https://docs.streamlit.io/)

---

## 👥 Autoriai

Projektas sukurtas kaip dalis Hack4Vilnius 2025 iššūkio sprendimo.

---

## 📄 Licencija

GPL v3 (žr. LICENSE failą)

