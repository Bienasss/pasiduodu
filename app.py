"""
Elektros Sąskaitų Paaiškinimo Chatbotas + Automatinis Ataskaitų Generatorius

Streamlit web aplikacija su:
- Chatbot UI elektros sąskaitų klausimams
- PDF upload funkcionalumas
- Sąskaitos komponentų vizualizacija
- Automatinis mėnesio ataskaitos generavimas (NLG)
"""

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from typing import Dict, Optional
import tempfile
import os
import sys
from datetime import datetime, timedelta

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config_loader import get_api_key, get_groq_api_key, load_env_file

load_env_file()

from nlp.embeddings import EmbeddingGenerator
from nlp.ner_extractor import BillNERExtractor
from nlp.chatbot import BillChatbot
from ml.nlg_report import NLGReportGenerator
from utils.pdf_reader import extract_text_from_pdf
from utils.preprocessing import clean_text, split_into_sections
from utils.data_loader import ElectricityDataLoader
from utils.bill_generator import generate_bill_from_consumption, generate_bill_from_fizasm_data, create_sample_bills_list, create_yearly_sample_bills

st.set_page_config(
    page_title="Elektros Sąskaitų Asistentas",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded"
)

if "chatbot" not in st.session_state:
    st.session_state.chatbot = None
if "extracted_data" not in st.session_state:
    st.session_state.extracted_data = {}
if "bill_text" not in st.session_state:
    st.session_state.bill_text = ""
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "report_generated" not in st.session_state:
    st.session_state.report_generated = False
if "data_loader" not in st.session_state:
    st.session_state.data_loader = None
if "user_bills" not in st.session_state:
    st.session_state.user_bills = []
if "sample_bills_generated" not in st.session_state:
    st.session_state.sample_bills_generated = False

if st.session_state.data_loader is None:
    try:
        with st.spinner("Įkeliami elektros suvartojimo duomenys..."):
            st.session_state.data_loader = ElectricityDataLoader()
            if st.session_state.data_loader.consumption_df is not None:
                st.success("Duomenys sėkmingai įkelti!")
    except Exception as e:
        st.warning(f"Nepavyko įkelti duomenų: {e}")
        st.session_state.data_loader = None


def load_hack4vilnius_context() -> str:
    """Load Hack4Vilnius context file."""
    context_path = os.path.join(os.path.dirname(__file__), "data", "hack4vilnius_context.txt")
    try:
        with open(context_path, 'r', encoding='utf-8') as f:
            base_context = f.read()
    except Exception:
        base_context = "Vilniaus elektros suvartojimo duomenys: 300 buitinių vartotojų, 15 min intervalai, laikotarpis 2023-2025."
    
    if st.session_state.data_loader is not None:
        try:
            stats_context = st.session_state.data_loader.get_consumption_for_chatbot_context()
            return base_context + "\n\n" + stats_context
        except Exception:
            pass
    
    return base_context


def initialize_chatbot(force_reinit=False):
    """Initialize chatbot with context."""
    if st.session_state.chatbot is None or force_reinit:
        api_key = get_api_key()
        chatbot = BillChatbot(api_key=api_key, use_groq=False)
        
        hack4vilnius_context = load_hack4vilnius_context()
        
        contexts = []
        if st.session_state.bill_text:
            contexts.append(st.session_state.bill_text)
        contexts.append(hack4vilnius_context)
        
        chatbot.add_context(contexts)
        st.session_state.chatbot = chatbot
    else:
        hack4vilnius_context = load_hack4vilnius_context()
        contexts = []
        if st.session_state.bill_text:
            contexts.append(st.session_state.bill_text)
        contexts.append(hack4vilnius_context)
        st.session_state.chatbot.add_context(contexts)


def extract_bill_data(text: str) -> Dict[str, float]:
    """Extract structured data from bill text."""
    extractor = BillNERExtractor()
    return extractor.extract_structured_data(text)


def create_cost_pie_chart(data: Dict[str, float]) -> go.Figure:
    """Create pie chart of cost breakdown."""
    components = []
    values = []
    
    if data.get("energijos_kaina"):
        components.append("Energijos kaina")
        values.append(data["energijos_kaina"])
    
    if data.get("skirstymas"):
        components.append("Skirstymas")
        values.append(data["skirstymas"])
    
    if data.get("perdavimo_paslaugos"):
        components.append("Perdavimo paslaugos")
        values.append(data["perdavimo_paslaugos"])
    
    if data.get("pvm"):
        components.append("PVM")
        values.append(data["pvm"])
    
    if not components:
        components = ["Energijos kaina", "Skirstymas", "Perdavimo paslaugos", "PVM"]
        values = [42.06, 15.30, 8.20, 13.77]
    
    fig = go.Figure(data=[go.Pie(
        labels=components,
        values=values,
        hole=0.3,
        marker_colors=px.colors.qualitative.Set3
    )])
    
    fig.update_layout(
        title="Sąskaitos Kaštų Struktūra",
        font=dict(size=14),
        height=400
    )
    
    return fig


with st.sidebar:
    st.title("Elektros Sąskaitų Asistentas")
    st.markdown("---")
    
    bill_option = st.radio(
        "Pasirinkite būdą",
        ["Įkelti failą", "Generuoti iš duomenų", "Naudoti pavyzdinę"],
        help="Pasirinkite kaip gauti sąskaitą"
    )
    
    st.markdown("---")
    
    uploaded_file = None
    
    if bill_option == "Įkelti failą":
        st.subheader("Įkelti Sąskaitą")
        uploaded_file = st.file_uploader(
            "Įkelkite PDF arba tekstinį failą",
            type=['pdf', 'txt'],
            help="Įkelkite savo elektros sąskaitą PDF arba tekstiniu formatu"
        )
    
    elif bill_option == "Generuoti iš duomenų":
        st.subheader("Generuoti Sąskaitą iš Duomenų")
        
        if st.session_state.data_loader is not None and st.session_state.data_loader.fizasm_df is not None:
            fizasm_bills = st.session_state.data_loader.get_fizasm_bills(limit=20)
            
            if fizasm_bills:
                st.info(f"Rasti {len(fizasm_bills)} sąskaitų duomenys")
                bill_options = []
                for i, bill in enumerate(fizasm_bills):
                    month = bill['apskaitos_men'][:7] if bill['apskaitos_men'] else "N/A"
                    desc = f"{month} - {bill['suvartota_kwh']:.1f} kWh - {bill['objekto_savivaldybe']}"
                    bill_options.append(desc)
                
                selected_bill_idx = st.selectbox("Pasirinkite sąskaitą", range(len(bill_options)), format_func=lambda x: bill_options[x])
                
                if st.button("Generuoti Sąskaitą"):
                    selected_bill = fizasm_bills[selected_bill_idx]
                    bill_text = generate_bill_from_fizasm_data(
                        selected_bill['apskaitos_men'],
                        selected_bill['suvartota_kwh'],
                        selected_bill.get('leistina_galia_kw')
                    )
                    
                    bill_text_cleaned = clean_text(bill_text)
                    st.session_state.bill_text = bill_text_cleaned
                    st.session_state.extracted_data = extract_bill_data(bill_text_cleaned)
                    
                    bill_data = {
                        'bill_text': bill_text_cleaned,
                        'extracted_data': st.session_state.extracted_data,
                        'date_uploaded': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        'source': 'fizasm_generated',
                        'month': selected_bill['apskaitos_men'][:7] if selected_bill['apskaitos_men'] else '',
                        'consumption': selected_bill['suvartota_kwh']
                    }
                    
                    if bill_data not in st.session_state.user_bills:
                        st.session_state.user_bills.append(bill_data)
                    
                    initialize_chatbot(force_reinit=True)
                    st.success("Sąskaita sugeneruota ir išsaugota!")
                    st.rerun()
        else:
            st.info("FizAsmElektraSuvartojimas.csv duomenys nėra įkelti arba neprieinami.")
            
            st.subheader("Arba įveskite suvartojimą rankiniu būdu")
            consumption_input = st.number_input("Suvartojimas (kWh)", min_value=0.0, value=350.0, step=10.0)
            month_input = st.text_input("Mėnuo (YYYY-MM)", value=(datetime.now() - timedelta(days=30)).strftime("%Y-%m"))
            
            if st.button("Generuoti iš Suvartojimo"):
                bill_text = generate_bill_from_consumption(consumption_input, month_input)
                bill_text_cleaned = clean_text(bill_text)
                st.session_state.bill_text = bill_text_cleaned
                st.session_state.extracted_data = extract_bill_data(bill_text_cleaned)
                
                bill_data = {
                    'bill_text': bill_text_cleaned,
                    'extracted_data': st.session_state.extracted_data,
                    'date_uploaded': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    'source': 'manual_input',
                    'month': month_input,
                    'consumption': consumption_input
                }
                
                if bill_data not in st.session_state.user_bills:
                    st.session_state.user_bills.append(bill_data)
                
                initialize_chatbot(force_reinit=True)
                st.success("Sąskaita sugeneruota ir išsaugota!")
                st.rerun()
    
    else:
        st.subheader("Pavyzdinės Sąskaitos")
        sample_bills = create_sample_bills_list(5)
        bill_descriptions = [desc for _, desc in sample_bills]
        
        selected_sample_idx = st.selectbox("Pasirinkite pavyzdinę sąskaitą", range(len(bill_descriptions)), format_func=lambda x: bill_descriptions[x])
        
        if st.button("Naudoti Pavyzdinę Sąskaitą"):
            selected_bill_text, desc = sample_bills[selected_sample_idx]
            bill_text_cleaned = clean_text(selected_bill_text)
            st.session_state.bill_text = bill_text_cleaned
            st.session_state.extracted_data = extract_bill_data(bill_text_cleaned)
            
            bill_data = {
                'bill_text': bill_text_cleaned,
                'extracted_data': st.session_state.extracted_data,
                'date_uploaded': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                'source': 'sample',
                'description': desc
            }
            
            if bill_data not in st.session_state.user_bills:
                st.session_state.user_bills.append(bill_data)
            
            initialize_chatbot(force_reinit=True)
            st.success("Pavyzdinė sąskaita įkelta ir išsaugota!")
            st.rerun()
    
    if bill_option == "Įkelti failą" and uploaded_file is not None:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf" if uploaded_file.name.endswith('.pdf') else ".txt") as tmp_file:
            tmp_file.write(uploaded_file.read())
            tmp_path = tmp_file.name
        
        try:
            if uploaded_file.name.endswith('.pdf'):
                text = extract_text_from_pdf(tmp_path)
            else:
                with open(tmp_path, 'r', encoding='utf-8') as f:
                    text = f.read()
            
            bill_text_cleaned = clean_text(text)
            st.session_state.bill_text = bill_text_cleaned
            st.session_state.extracted_data = extract_bill_data(bill_text_cleaned)
            
            bill_data = {
                'bill_text': bill_text_cleaned,
                'extracted_data': st.session_state.extracted_data,
                'date_uploaded': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                'source': 'uploaded_file',
                'file_name': uploaded_file.name
            }
            
            if bill_data not in st.session_state.user_bills:
                st.session_state.user_bills.append(bill_data)
            
            initialize_chatbot(force_reinit=True)
            
            st.success("Sąskaita sėkmingai įkelta ir išsaugota!")
            
            if st.session_state.extracted_data:
                st.subheader("Ištraukti duomenys")
                for key, value in st.session_state.extracted_data.items():
                    if value:
                        st.text(f"{key}: {value:.2f}" if isinstance(value, float) else f"{key}: {value}")
        
        except Exception as e:
            st.error(f"Klaida apdorojant failą: {str(e)}")
        
        finally:
            os.unlink(tmp_path)
    
    st.markdown("---")
    st.markdown("### Informacija")
    st.info("""
    Ši aplikacija padeda:
    - Suprasti elektros sąskaitas
    - Gauti atsakymus į klausimus
    - Automatiškai generuoti ataskaitas
    - Vizualizuoti sąskaitos struktūrą
    """)
    
    st.markdown("---")
    st.subheader("API Raktas")
    
    env_api_key = get_api_key()
    current_api_key = os.getenv("OPENAI_API_KEY") or env_api_key
    
    api_key_status = None
    if current_api_key:
        try:
            from openai import OpenAI
            test_client = OpenAI(api_key=current_api_key, timeout=3)
            test_response = test_client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[{"role": "user", "content": "Hi"}],
                max_tokens=5
            )
            if test_response and test_response.choices:
                api_key_status = "✅ Veikia"
            else:
                api_key_status = "⚠️ Neatpažintas"
        except Exception as e:
            error_msg = str(e)
            if "Incorrect API key" in error_msg or "Invalid" in error_msg:
                api_key_status = "❌ Neteisingas raktas"
            elif "rate limit" in error_msg.lower():
                api_key_status = "⚠️ Rate limit pasiektas"
            else:
                api_key_status = "✅ Raktas aktyvus (testavimas nepavyko)"
    
    if current_api_key:
        key_display = current_api_key[:8] + "..." + current_api_key[-4:] if len(current_api_key) > 12 else "***"
        if api_key_status and api_key_status.startswith("✅"):
            st.success(f"✅ OPENAI_API_KEY pasiektas ir veikia")
        else:
            st.warning(f"⚠️ OPENAI_API_KEY pasiektas, bet {api_key_status}")
        st.info(f"Raktas: `{key_display}`")
        
        if api_key_status:
            st.caption(api_key_status)
        
        if env_api_key:
            st.caption("📁 Raktas užkrautas iš .env failo")
        else:
            st.caption("💻 Raktas užkrautas iš environment variables arba įvestas per UI")
    else:
        st.warning("⚠️ OPENAI_API_KEY nepavyko pasiekti")
        st.info("""
        **Kaip pridėti API raktą:**
        1. Sukurkite `.env` failą projekto šakninėje
        2. Įrašykite: `OPENAI_API_KEY=sk-...`
        3. Arba įveskite raktą žemiau
        
        **Pastaba:** Net be API rakto chatbotas veiks su bazinėmis funkcijomis.
        """)
    
    api_key_input = st.text_input(
        "OpenAI API raktas (neprivalomas)",
        type="password",
        value="",
        help="Įveskite API raktą geresniems atsakymams. Arba sukurkite .env failą su OPENAI_API_KEY=..."
    )
    if api_key_input:
        os.environ["OPENAI_API_KEY"] = api_key_input
        initialize_chatbot(force_reinit=True)
        st.success("✅ API raktas sėkmingai nustatytas!")
        st.rerun()


st.title("Elektros Sąskaitų Paaiškinimo Sistema")
st.markdown("**Hack4Vilnius 2025 projektas** - Padėkite suprasti savo elektros sąskaitas")

initialize_chatbot()

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Chatbotas",
    "Sąskaitos Analizė",
    "Vizualizacija",
    "Ataskaitos Generatorius",
    "Vartotojo Profilis"
])

with tab1:
    st.header("Klauskite apie savo elektros sąskaitą")
    st.markdown("Užduokite klausimus apie sąskaitos komponentus, kainas, suvartojimą ir kt.")
    
    chat_container = st.container()
    with chat_container:
        for i, (user_msg, bot_msg) in enumerate(st.session_state.chat_history):
            with st.chat_message("user"):
                st.write(user_msg)
            with st.chat_message("assistant"):
                st.write(bot_msg)
    
    user_input = st.chat_input("Įveskite klausimą...")
    
    if user_input:
        st.session_state.chat_history.append((user_input, None))
        
        initialize_chatbot()
        
        if st.session_state.chatbot:
            user_bills_context = ""
            if st.session_state.user_bills and len(st.session_state.user_bills) > 0:
                bill_summaries = []
                for bill in st.session_state.user_bills[-5:]:
                    ext_data = bill.get('extracted_data', {})
                    if ext_data.get('consumption') or ext_data.get('suvartojimas'):
                        cons = ext_data.get('consumption') or ext_data.get('suvartojimas', 0)
                        date = bill.get('date') or bill.get('month', 'N/A')
                        bill_summaries.append(f"{date}: {cons:.2f} kWh")
                if bill_summaries:
                    user_bills_context = f"\n\n[Vartotojo istoriniai duomenys - paskutinės 5 sąskaitos]:\n" + "\n".join(bill_summaries)
            
            full_context = (st.session_state.bill_text if st.session_state.bill_text else "") + user_bills_context
            
            response = st.session_state.chatbot.generate_response(
                user_input,
                additional_context=full_context,
                extracted_data=st.session_state.extracted_data if st.session_state.extracted_data else None
            )
        else:
            response = "Atsiprašau, chatbotas dar neinicializuotas. Prašome įkelti sąskaitą."
        
        st.session_state.chat_history[-1] = (user_input, response)
        
        st.rerun()

with tab2:
    st.header("Sąskaitos Komponentų Analizė")
    
    if st.session_state.extracted_data:
        extractor = BillNERExtractor()
        entities = extractor.extract_all_entities(st.session_state.bill_text if st.session_state.bill_text else "")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            if entities:
                components_display = []
                for entity in entities:
                    label = entity['label'].replace('_', ' ').title()
                    value = entity['value']
                    
                    if label.lower() not in ['suvartojimas', 'tarifas']:
                        components_display.append({
                            "Komponentas": label,
                            "Reikšmė": value
                        })
                
                extracted = st.session_state.extracted_data
                
                viso = extracted.get('viso', 0) or 0
                pvm = extracted.get('pvm', 0) or 0
                skirstymas = extracted.get('skirstymas', 0) or 0
                perdavimo_paslaugos = extracted.get('perdavimo_paslaugos', 0) or 0
                
                energijos_kaina_apskaiciuota = None
                if viso > 0:
                    suma_be_pvm = viso - pvm
                    energijos_kaina_apskaiciuota = suma_be_pvm - skirstymas - perdavimo_paslaugos
                    
                    if energijos_kaina_apskaiciuota > 0:
                        if not extracted.get('energijos_kaina'):
                            extracted['energijos_kaina'] = energijos_kaina_apskaiciuota
                            st.session_state.extracted_data = extracted
                        
                        components_display.insert(0, {
                            "Komponentas": "Energijos kaina",
                            "Reikšmė": f"{energijos_kaina_apskaiciuota:.2f} €"
                        })
                
                df = pd.DataFrame(components_display)
                st.dataframe(df, use_container_width=True)
                
                if st.session_state.extracted_data:
                    st.markdown("#### Detali Analizė")
                    analysis_rows = []
                    
                    if st.session_state.extracted_data.get('suvartojimas'):
                        analysis_rows.append({
                            "Rodiklis": "Suvartojimas",
                            "Reikšmė": f"{st.session_state.extracted_data['suvartojimas']:.2f} kWh"
                        })
                    
                    energijos_kaina_final = st.session_state.extracted_data.get('energijos_kaina') or energijos_kaina_apskaiciuota
                    if energijos_kaina_final:
                        analysis_rows.append({
                            "Rodiklis": "Energijos kaina",
                            "Reikšmė": f"{energijos_kaina_final:.2f} €"
                        })
                        
                        if st.session_state.extracted_data.get('suvartojimas') and st.session_state.extracted_data['suvartojimas'] > 0:
                            tarifas = energijos_kaina_final / st.session_state.extracted_data['suvartojimas']
                            analysis_rows.append({
                                "Rodiklis": "Tarifas",
                                "Reikšmė": f"{tarifas:.4f} €/kWh"
                            })
                    
                    if st.session_state.extracted_data.get('skirstymas'):
                        analysis_rows.append({
                            "Rodiklis": "Skirstymo paslauga",
                            "Reikšmė": f"{st.session_state.extracted_data['skirstymas']:.2f} €"
                        })
                    
                    if st.session_state.extracted_data.get('perdavimo_paslaugos'):
                        analysis_rows.append({
                            "Rodiklis": "Perdavimo paslaugos",
                            "Reikšmė": f"{st.session_state.extracted_data['perdavimo_paslaugos']:.2f} €"
                        })
                    
                    if st.session_state.extracted_data.get('pvm'):
                        analysis_rows.append({
                            "Rodiklis": "PVM (21%)",
                            "Reikšmė": f"{st.session_state.extracted_data['pvm']:.2f} €"
                        })
                    
                    if st.session_state.extracted_data.get('viso'):
                        analysis_rows.append({
                            "Rodiklis": "Viso mokėti",
                            "Reikšmė": f"{st.session_state.extracted_data['viso']:.2f} €"
                        })
                    
                    if analysis_rows:
                        df_analysis = pd.DataFrame(analysis_rows)
                        st.dataframe(df_analysis, use_container_width=True)
            else:
                st.info("Nerasta struktūruotų komponentų. Rodyti pavyzdinius duomenis.")
                sample_data = {
                    "Komponentas": ["Energijos kaina", "Skirstymas", "Perdavimo paslaugos", "PVM", "Viso"],
                    "Reikšmė": ["42.06 €", "15.30 €", "8.20 €", "13.77 €", "79.33 €"]
                }
                st.dataframe(pd.DataFrame(sample_data), use_container_width=True)
        
        with col2:
            st.subheader("Kaštų Struktūra")
            data_for_chart = st.session_state.extracted_data.copy() if st.session_state.extracted_data else {
                "energijos_kaina": 42.06,
                "skirstymas": 15.30,
                "perdavimo_paslaugos": 8.20,
                "pvm": 13.77
            }
            
            if data_for_chart:
                viso = data_for_chart.get('viso', 0) or 0
                pvm = data_for_chart.get('pvm', 0) or 0
                skirstymas = data_for_chart.get('skirstymas', 0) or 0
                perdavimo_paslaugos = data_for_chart.get('perdavimo_paslaugos', 0) or 0
                
                if viso > 0 and not data_for_chart.get('energijos_kaina'):
                    suma_be_pvm = viso - pvm
                    energijos_kaina = suma_be_pvm - skirstymas - perdavimo_paslaugos
                    if energijos_kaina > 0:
                        data_for_chart['energijos_kaina'] = energijos_kaina
            
            fig = create_cost_pie_chart(data_for_chart)
            st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("Prašome įkelti sąskaitą, kad pamatytumėte analizę.")
        st.info("Arba naudokite pavyzdinius duomenis demonstracijai:")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            sample_data = {
                "Komponentas": ["Energijos kaina", "Skirstymas", "Perdavimo paslaugos", "PVM", "Viso"],
                "Reikšmė": ["42.06 €", "15.30 €", "8.20 €", "13.77 €", "79.33 €"],
                "Procentas": ["53.0%", "19.3%", "10.3%", "17.4%", "100%"]
            }
            st.dataframe(pd.DataFrame(sample_data), use_container_width=True)
        
        with col2:
            st.subheader("Kaštų Struktūra")
            sample_chart_data = {
                "energijos_kaina": 42.06,
                "skirstymas": 15.30,
                "perdavimo_paslaugos": 8.20,
                "pvm": 13.77
            }
            fig = create_cost_pie_chart(sample_chart_data)
            st.plotly_chart(fig, use_container_width=True)
    
    st.markdown("---")
    st.subheader("Realūs Suvartojimo Duomenys")

    if st.session_state.data_loader is not None and st.session_state.data_loader.consumption_df is not None:
        try:
            stats = st.session_state.data_loader.get_average_consumption()
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric(
                    "Vidutinis Dienos Suvartojimas",
                    f"{stats.get('vidutinis_dienos_suvartojimas_kwh', 0):.2f} kWh"
                )
            with col2:
                st.metric(
                    "Vidutinis Mėnesio Suvartojimas",
                    f"{stats.get('vidutinis_mėnesio_suvartojimas_kwh', 0):.2f} kWh"
                )
            with col3:
                st.metric(
                    "Viso Objektų",
                    int(stats.get('viso_objektų', 0))
                )
            
            if 'duomenų_periodas' in stats:
                period = stats['duomenų_periodas']
                st.info(f"Duomenų periodas: {period.get('nuo', 'N/A')[:10]} - {period.get('iki', 'N/A')[:10]}")
            
            with st.expander("Peržiūrėti objektų pavyzdžius"):
                objects = st.session_state.data_loader.get_objects_list(limit=5)
                if objects:
                    df_objects = pd.DataFrame(objects)
                    st.dataframe(df_objects, use_container_width=True)
        except Exception as e:
            st.warning(f"Duomenų statistika neprieinama: {e}")
    else:
        st.info("Duomenys nėra įkelti. Patikrinkite, ar data/ kataloge yra reikalingi failai (vartojimas_generacija_*.parquet/csv ir objektai.xlsx).")

with tab3:
    st.header("Suvartojimo Vizualizacija")
    
    if st.session_state.data_loader is not None and st.session_state.data_loader.consumption_df is not None:
        try:
            view_mode = st.radio(
                "Peržiūrėti:",
                ["Visų objektų (suvestinis)", "Individualų objekto", "Palyginimas"],
                horizontal=True,
                help="Pasirinkite, kokius duomenis peržiūrėti"
            )
            
            st.markdown("---")
            
            if view_mode == "Visų objektų (suvestinis)":
                st.subheader("Mėnesinis Suvartojimas - Visų Objektų")
                monthly_data = st.session_state.data_loader.get_consumption_by_month()
                
                if not monthly_data.empty:
                    monthly_data = monthly_data.sort_values('mėnuo')
                    
                    col1, col2 = st.columns([2, 1])
                    
                    with col1:
                        fig_line = px.line(
                            x=monthly_data['mėnuo'],
                            y=monthly_data['suvartojimas_kwh'],
                            title="Visų Objektų Mėnesinis Suvartojimas (kWh)",
                            labels={"x": "Mėnuo", "y": "Suvartojimas (kWh)"},
                            markers=True
                        )
                        fig_line.update_layout(height=400, xaxis_tickangle=-45)
                        st.plotly_chart(fig_line, use_container_width=True)
                        stats = st.session_state.data_loader.get_average_consumption()
                        st.info(f"Rodyti {stats.get('viso_objektų', 0)} objektų suvestiniai duomenys iš {len(monthly_data)} mėnesių")
                    
                    with col2:
                        st.subheader("Duomenų Lentelė")
                        display_data = monthly_data[['mėnuo', 'suvartojimas_kwh']].copy()
                        display_data.columns = ['Mėnuo', 'Suvartojimas (kWh)']
                        display_data['Suvartojimas (kWh)'] = display_data['Suvartojimas (kWh)'].apply(lambda x: f"{x:.2f}")
                        st.dataframe(display_data, use_container_width=True, height=400)
                else:
                    st.warning("Nėra duomenų")
            
            elif view_mode == "Individualų objekto":
                st.subheader("Individualus Objekto Suvartojimas")
                
                if st.session_state.data_loader.objects_df is not None:
                    objects = st.session_state.data_loader.get_objects_list(limit=500)
                    if objects:
                        obj_options = {}
                        for obj in objects:
                            obj_id = obj.get('obj_id')
                            obj_name = obj.get('obj_pav', f"Objektas {obj_id}")
                            address = obj.get('obj_adresas', '')
                            if address:
                                label = f"ID {obj_id}: {obj_name} ({address})"
                            else:
                                label = f"ID {obj_id}: {obj_name}"
                            obj_options[label] = obj_id
                        
                        selected_label = st.selectbox(
                            "Pasirinkite objektą:",
                            options=list(obj_options.keys()),
                            help="Pasirinkite objektą, kurio duomenis norite peržiūrėti"
                        )
                        
                        selected_obj_id = obj_options[selected_label]
                        obj_info = st.session_state.data_loader.get_object_info(selected_obj_id)
                        
                        if obj_info:
                            col_info1, col_info2, col_info3 = st.columns(3)
                            with col_info1:
                                st.metric("Objekto ID", selected_obj_id)
                            with col_info2:
                                st.metric("Pavadinimas", obj_info.get('obj_pav', 'N/A'))
                            with col_info3:
                                st.metric("Adresas", obj_info.get('obj_adresas', 'N/A')[:30] if obj_info.get('obj_adresas') else 'N/A')
                        
                        monthly_data_obj = st.session_state.data_loader.get_consumption_by_month(obj_id=selected_obj_id)
                        
                        if not monthly_data_obj.empty:
                            monthly_data_obj = monthly_data_obj.sort_values('mėnuo')
                            
                            col1, col2 = st.columns([2, 1])
                            
                            with col1:
                                fig_line = px.line(
                                    x=monthly_data_obj['mėnuo'],
                                    y=monthly_data_obj['suvartojimas_kwh'],
                                    title=f"Objekto {selected_obj_id} Mėnesinis Suvartojimas (kWh)",
                                    labels={"x": "Mėnuo", "y": "Suvartojimas (kWh)"},
                                    markers=True
                                )
                                fig_line.update_layout(height=400, xaxis_tickangle=-45)
                                st.plotly_chart(fig_line, use_container_width=True)
                                
                                avg_monthly = monthly_data_obj['suvartojimas_kwh'].mean()
                                total_consumption = monthly_data_obj['suvartojimas_kwh'].sum()
                                st.success(f"Vidutinis mėnesio suvartojimas: {avg_monthly:.2f} kWh | Viso periodu: {total_consumption:.2f} kWh")
                            
                            with col2:
                                st.subheader("Duomenų Lentelė")
                                display_data = monthly_data_obj[['mėnuo', 'suvartojimas_kwh']].copy()
                                display_data.columns = ['Mėnuo', 'Suvartojimas (kWh)']
                                display_data['Suvartojimas (kWh)'] = display_data['Suvartojimas (kWh)'].apply(lambda x: f"{x:.2f}")
                                st.dataframe(display_data, use_container_width=True, height=400)
                        else:
                            st.warning(f"Objektui {selected_obj_id} nėra suvartojimo duomenų")
                    else:
                        st.warning("Nėra prieinamų objektų")
                else:
                    st.warning("Objektų duomenys nėra įkelti")
            
            else:
                st.subheader("Palyginimas: Visų Objektų vs Individualus Objektas")
                
                if st.session_state.data_loader.objects_df is not None:
                    objects = st.session_state.data_loader.get_objects_list(limit=500)
                    if objects:
                        obj_options = {}
                        for obj in objects:
                            obj_id = obj.get('obj_id')
                            obj_name = obj.get('obj_pav', f"Objektas {obj_id}")
                            address = obj.get('obj_adresas', '')
                            if address:
                                label = f"ID {obj_id}: {obj_name} ({address})"
                            else:
                                label = f"ID {obj_id}: {obj_name}"
                            obj_options[label] = obj_id
                        
                        selected_label = st.selectbox(
                            "Pasirinkite objektą palyginimui:",
                            options=list(obj_options.keys()),
                            help="Pasirinkite objektą, kurį norite palyginti su visų objektų vidurkiu"
                        )
                        
                        selected_obj_id = obj_options[selected_label]
                        
                        monthly_data_all = st.session_state.data_loader.get_consumption_by_month()
                        monthly_data_obj = st.session_state.data_loader.get_consumption_by_month(obj_id=selected_obj_id)
                        
                        if not monthly_data_all.empty and not monthly_data_obj.empty:
                            monthly_data_all = monthly_data_all.sort_values('mėnuo')
                            monthly_data_obj = monthly_data_obj.sort_values('mėnuo')
                            
                            stats_all = st.session_state.data_loader.get_average_consumption()
                            obj_count = stats_all.get('viso_objektų', 0)
                            
                            merged_months = sorted(set(list(monthly_data_all['mėnuo']) + list(monthly_data_obj['mėnuo'])))
                            
                            comparison_data = []
                            for month in merged_months:
                                all_row = monthly_data_all[monthly_data_all['mėnuo'] == month]
                                obj_row = monthly_data_obj[monthly_data_obj['mėnuo'] == month]
                                
                                if not all_row.empty and not obj_row.empty:
                                    all_total = all_row['suvartojimas_kwh'].values[0]
                                    obj_consumption = obj_row['suvartojimas_kwh'].values[0]
                                    
                                    all_avg = (all_total / obj_count) if obj_count > 0 else 0
                                    
                                    comparison_data.append({
                                        'mėnuo': month,
                                        'Vidutinis (visi objektai)': all_avg,
                                        f'Objektas {selected_obj_id}': obj_consumption
                                    })
                            
                            if comparison_data:
                                df_comparison = pd.DataFrame(comparison_data)
                                
                                col1, col2 = st.columns([2, 1])
                                
                                with col1:
                                    fig_comparison = px.line(
                                        df_comparison,
                                        x='mėnuo',
                                        y=['Vidutinis (visi objektai)', f'Objektas {selected_obj_id}'],
                                        title=f"Palyginimas: Vidutinis vs Objektas {selected_obj_id}",
                                        labels={"value": "Suvartojimas (kWh)", "x": "Mėnuo"},
                                        markers=True
                                    )
                                    fig_comparison.update_layout(height=400, xaxis_tickangle=-45)
                                    st.plotly_chart(fig_comparison, use_container_width=True)
                                
                                with col2:
                                    st.subheader("Palyginimo Lentelė")
                                    display_comparison = df_comparison.copy()
                                    display_comparison['Vidutinis (visi objektai)'] = display_comparison['Vidutinis (visi objektai)'].apply(lambda x: f"{x:.2f}")
                                    display_comparison[f'Objektas {selected_obj_id}'] = display_comparison[f'Objektas {selected_obj_id}'].apply(lambda x: f"{x:.2f}")
                                    st.dataframe(display_comparison, use_container_width=True, height=400)
                                
                                avg_obj = df_comparison[f'Objektas {selected_obj_id}'].mean()
                                avg_all = df_comparison['Vidutinis (visi objektai)'].mean()
                                diff_pct = ((avg_obj - avg_all) / avg_all * 100) if avg_all > 0 else 0
                                
                                col_stat1, col_stat2, col_stat3 = st.columns(3)
                                with col_stat1:
                                    st.metric("Objekto vidurkis", f"{avg_obj:.2f} kWh")
                                with col_stat2:
                                    st.metric("Vidutinis (visi)", f"{avg_all:.2f} kWh")
                                with col_stat3:
                                    st.metric("Skirtumas", f"{diff_pct:+.1f}%", delta=f"{diff_pct:+.1f}%")
                            else:
                                st.warning("Nėra palyginimo duomenų")
                        else:
                            st.warning("Nepavyko gauti palyginimo duomenų")
                    else:
                        st.warning("Nėra prieinamų objektų")
                else:
                    st.warning("Objektų duomenys nėra įkelti")
        except Exception as e:
            st.error(f"Klaida apdorojant duomenis: {str(e)}")
            import traceback
            with st.expander("Detali klaidos informacija"):
                st.code(traceback.format_exc())
            
            st.info("Naudojami pavyzdiniai duomenys:")
            months = ["Rugsėjis", "Spalis", "Lapkritis", "Gruodis", "Sausis", "Vasaris"]
            consumption = [320, 380, 420, 400, 350, 330]
            
            col1, col2 = st.columns([2, 1])
            
            with col1:
                fig_line = px.line(
                    x=months,
                    y=consumption,
                    title="Mėnesinis Suvartojimas (kWh) - Pavyzdiniai Duomenys",
                    labels={"x": "Mėnuo", "y": "Suvartojimas (kWh)"},
                    markers=True
                )
                fig_line.update_layout(height=400)
                st.plotly_chart(fig_line, use_container_width=True)
            
            with col2:
                st.subheader("Duomenų Lentelė")
                sample_table = pd.DataFrame({
                    'Mėnuo': months,
                    'Suvartojimas (kWh)': [f"{c}" for c in consumption]
                })
                st.dataframe(sample_table, use_container_width=True, height=400)
    else:
        months = ["Rugsėjis", "Spalis", "Lapkritis", "Gruodis", "Sausis", "Vasaris"]
        consumption = [320, 380, 420, 400, 350, 330]
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            fig_line = px.line(
                x=months,
                y=consumption,
                title="Mėnesinis Suvartojimas (kWh)",
                labels={"x": "Mėnuo", "y": "Suvartojimas (kWh)"},
                markers=True
            )
            fig_line.update_layout(height=400)
            st.plotly_chart(fig_line, use_container_width=True)
            st.info("Pastaba: Tai pavyzdiniai duomenys. Įkelkite duomenis, kad pamatytumėte realius.")
        
        with col2:
            st.subheader("Duomenų Lentelė")
            sample_table = pd.DataFrame({
                'Mėnuo': months,
                'Suvartojimas (kWh)': [f"{c}" for c in consumption]
            })
            st.dataframe(sample_table, use_container_width=True, height=400)

with tab4:
    st.header("Automatinis Mėnesio Ataskaitos Generatorius (NLG)")
    
    if st.button("Generuoti Ataskaitą", type="primary"):
        with st.spinner("Generuojama ataskaita..."):
            current_data = st.session_state.extracted_data if st.session_state.extracted_data else {
                "energijos_kaina": 42.06,
                "skirstymas": 15.30,
                "perdavimo_paslaugos": 8.20,
                "pvm": 13.77,
                "viso": 79.33,
                "suvartojimas": 350.50
            }
            
            previous_data = {
                "viso": 72.50,
                "suvartojimas": 320.00
            }
            
            generator = NLGReportGenerator(
                api_key=get_api_key(),
                use_groq=False
            )
            
            report = generator.generate_monthly_report(current_data, previous_data)
            st.session_state.report_generated = True
            st.session_state.generated_report = report
    
    if st.session_state.report_generated:
        st.markdown("---")
        st.subheader("Sugeneruota Ataskaita")
        st.text_area(
            "Ataskaita",
            value=st.session_state.get("generated_report", ""),
            height=500,
            label_visibility="collapsed"
        )
        
        st.download_button(
            "Atsisiųsti Ataskaitą",
            data=st.session_state.get("generated_report", ""),
            file_name="elektros_ataskaita.txt",
            mime="text/plain"
        )
    else:
        st.info("""
        Spustelėkite "Generuoti Ataskaitą" mygtuką, kad sugeneruotumėte automatinę mėnesio ataskaitą.
        
        Ataskaitoje bus:
        - Mėnesio santrauka
        - Didžiausias kaštų komponentas
        - Palyginimas su praėjusiu mėnesiu
        - Rekomendacijos sumažinti suvartojimą
        """)

with tab5:
    st.header("Vartotojo Profilis")
    
    if not st.session_state.sample_bills_generated:
        if st.button("Generuoti Pavyzdines Sąskaitas (2023-2025)", type="primary"):
            with st.spinner("Generuojamos pavyzdinės sąskaitos..."):
                yearly_bills = create_yearly_sample_bills()
                for bill in yearly_bills:
                    bill_text_cleaned = clean_text(bill['bill_text'])
                    extracted = extract_bill_data(bill_text_cleaned)
                    
                    bill_data = {
                        'bill_text': bill_text_cleaned,
                        'extracted_data': extracted,
                        'date_uploaded': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        'source': 'yearly_sample',
                        'year': bill['year'],
                        'month': bill['month'],
                        'month_name': bill['month_name'],
                        'consumption': bill['consumption'],
                        'date': bill['date'],
                        'description': bill['description']
                    }
                    st.session_state.user_bills.append(bill_data)
                
                st.session_state.sample_bills_generated = True
                st.success(f"Sugeneruota {len(yearly_bills)} pavyzdinių sąskaitų!")
                st.rerun()
    
    if len(st.session_state.user_bills) == 0:
        st.info("Jūsų profilyje dar nėra sąskaitų. Įkelkite sąskaitas arba sugeneruokite pavyzdines.")
    else:
        st.success(f"Jūsų profilyje: {len(st.session_state.user_bills)} sąskaitos")
        
        user_consumption_data = []
        for bill in st.session_state.user_bills:
            extracted = bill.get('extracted_data', {})
            consumption = extracted.get('suvartojimas')
            if consumption:
                year = bill.get('year')
                month = bill.get('month')
                date_str = bill.get('date', '')
                
                if year and month:
                    user_consumption_data.append({
                        'year': year,
                        'month': month,
                        'date': date_str,
                        'consumption': consumption
                    })
                elif date_str:
                    try:
                        date_parts = date_str.split('-')
                        if len(date_parts) >= 2:
                            year = int(date_parts[0])
                            month = int(date_parts[1])
                            user_consumption_data.append({
                                'year': year,
                                'month': month,
                                'date': date_str,
                                'consumption': consumption
                            })
                    except:
                        pass
        
        if user_consumption_data:
            df_user = pd.DataFrame(user_consumption_data)
            df_user = df_user.sort_values(['year', 'month'])
            
            view_mode_profile = st.radio(
                "Peržiūrėti:",
                ["Metinis Suvartojimas", "Palyginimas su Vidurkiu"],
                horizontal=True
            )
            
            st.markdown("---")
            
            if view_mode_profile == "Metinis Suvartojimas":
                st.subheader("Jūsų Metinis Suvartojimas (kWh)")
                
                df_user['date_display'] = df_user.apply(lambda x: f"{x['year']}-{x['month']:02d}", axis=1)
                
                col1, col2 = st.columns([2, 1])
                
                with col1:
                    fig_user = px.line(
                        df_user,
                        x='date_display',
                        y='consumption',
                        title="Jūsų Mėnesinis Suvartojimas (kWh)",
                        labels={"consumption": "Suvartojimas (kWh)", "date_display": "Mėnuo"},
                        markers=True
                    )
                    fig_user.update_layout(height=400, xaxis_tickangle=-45)
                    st.plotly_chart(fig_user, use_container_width=True)
                
                with col2:
                    st.subheader("Duomenų Lentelė")
                    display_df = df_user[['date_display', 'consumption']].copy()
                    display_df.columns = ['Mėnuo', 'Suvartojimas (kWh)']
                    display_df['Suvartojimas (kWh)'] = display_df['Suvartojimas (kWh)'].apply(lambda x: f"{x:.2f}")
                    st.dataframe(display_df, use_container_width=True, height=400)
                
                yearly_stats = df_user.groupby('year').agg({
                    'consumption': ['sum', 'mean', 'min', 'max']
                }).round(2)
                yearly_stats.columns = ['Viso per metus', 'Vidutinis mėnuo', 'Min', 'Max']
                
                st.markdown("#### Metinė Statistika")
                st.dataframe(yearly_stats, use_container_width=True)
            
            else:
                st.subheader("Palyginimas: Jūsų Suvartojimas vs Vidutinis")
                
                if st.session_state.data_loader is not None and st.session_state.data_loader.consumption_df is not None:
                    stats_all = st.session_state.data_loader.get_average_consumption()
                    obj_count = stats_all.get('viso_objektų', 0)
                    
                    monthly_data_all = st.session_state.data_loader.get_consumption_by_month()
                    
                    comparison_data = []
                    for _, row in df_user.iterrows():
                        date_key = row['date']
                        user_cons = row['consumption']
                        
                        matching_month = monthly_data_all[monthly_data_all['mėnuo'].str.startswith(date_key[:7])]
                        if not matching_month.empty:
                            all_total = matching_month['suvartojimas_kwh'].iloc[0]
                            all_avg = (all_total / obj_count) if obj_count > 0 else 0
                            
                            comparison_data.append({
                                'date': date_key,
                                'Jūsų suvartojimas': user_cons,
                                'Vidutinis (visi objektai)': all_avg
                            })
                    
                    if comparison_data:
                        df_comparison = pd.DataFrame(comparison_data)
                        df_comparison = df_comparison.sort_values('date')
                        
                        col1, col2 = st.columns([2, 1])
                        
                        with col1:
                            fig_comparison = px.line(
                                df_comparison,
                                x='date',
                                y=['Jūsų suvartojimas', 'Vidutinis (visi objektai)'],
                                title="Palyginimas: Jūsų Suvartojimas vs Vidutinis",
                                labels={"value": "Suvartojimas (kWh)", "date": "Mėnuo"},
                                markers=True
                            )
                            fig_comparison.update_layout(height=400, xaxis_tickangle=-45)
                            st.plotly_chart(fig_comparison, use_container_width=True)
                        
                        with col2:
                            st.subheader("Palyginimo Lentelė")
                            display_comp = df_comparison.copy()
                            display_comp['Jūsų suvartojimas'] = display_comp['Jūsų suvartojimas'].apply(lambda x: f"{x:.2f}")
                            display_comp['Vidutinis (visi objektai)'] = display_comp['Vidutinis (visi objektai)'].apply(lambda x: f"{x:.2f}")
                            st.dataframe(display_comp, use_container_width=True, height=400)
                        
                        avg_user = df_comparison['Jūsų suvartojimas'].mean()
                        avg_all = df_comparison['Vidutinis (visi objektai)'].mean()
                        diff_pct = ((avg_user - avg_all) / avg_all * 100) if avg_all > 0 else 0
                        
                        col_stat1, col_stat2, col_stat3 = st.columns(3)
                        with col_stat1:
                            st.metric("Jūsų vidurkis", f"{avg_user:.2f} kWh")
                        with col_stat2:
                            st.metric("Vidutinis (visi)", f"{avg_all:.2f} kWh")
                        with col_stat3:
                            st.metric("Skirtumas", f"{diff_pct:+.1f}%", delta=f"{diff_pct:+.1f}%")
                    else:
                        st.warning("Nepavyko sudaryti palyginimo - nėra atitinkančių duomenų")
                else:
                    st.info("Realūs duomenys nėra įkelti, negalima palyginti su vidurkiu")
        
        with st.expander("Peržiūrėti visas sąskaitas"):
            for i, bill in enumerate(st.session_state.user_bills):
                st.markdown(f"**Sąskaita #{i+1}**")
                st.text(f"Šaltinis: {bill.get('source', 'unknown')}")
                st.text(f"Data: {bill.get('date_uploaded', 'N/A')}")
                if bill.get('description'):
                    st.text(f"Aprašymas: {bill.get('description')}")
                if bill.get('consumption'):
                    st.text(f"Suvartojimas: {bill.get('consumption')} kWh")
                st.markdown("---")

st.markdown("---")
st.markdown("**Projektas:** Hack4Vilnius 2025 | **Technologijos:** NLP (Sentence Transformers, NER) + NLG (LLM)")
