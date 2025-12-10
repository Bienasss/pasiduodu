"""
Chatbot Module for Electricity Bill Q&A

This module combines embeddings-based semantic search with LLM-based response generation.
It retrieves relevant context from documents and generates natural language explanations.

Architecture:
1. User query -> embedding
2. Semantic search over document embeddings
3. Retrieve top-k relevant sections
4. Generate response using LLM with retrieved context
5. Return explanation to user
"""

import os
from typing import List, Optional
from openai import OpenAI
from .embeddings import EmbeddingGenerator


class BillChatbot:
    """Chatbot that answers questions about electricity bills using NLP."""
    
    def __init__(self, api_key: Optional[str] = None, use_groq: bool = False):
        """
        Initialize chatbot with LLM client.
        
        Args:
            api_key: API key for OpenAI/Groq (or from env)
            use_groq: If True, use Groq API instead of OpenAI
        """
        self.api_key = api_key or os.getenv("OPENAI_API_KEY") or os.getenv("GROQ_API_KEY")
        self.use_groq = use_groq
        
        if self.use_groq:
            base_url = "https://api.groq.com/openai/v1"
            api_key = api_key or os.getenv("GROQ_API_KEY")
        else:
            base_url = None
            api_key = api_key or os.getenv("OPENAI_API_KEY")
        
        if api_key:
            self.client = OpenAI(api_key=api_key, base_url=base_url)
        else:
            self.client = None
        
        self.embedding_generator = EmbeddingGenerator()
        self.document_contexts = []
        self.document_embeddings = None
    
    def add_context(self, contexts: List[str]):
        """
        Add document contexts for retrieval.
        
        Args:
            contexts: List of text documents to search over
        """
        self.document_contexts = contexts
        if contexts:
            self.document_embeddings = self.embedding_generator.embed_documents(contexts)
    
    def generate_response(
        self, 
        query: str, 
        additional_context: str = "",
        extracted_data: dict = None
    ) -> str:
        """
        Generate chatbot response to user query.
        
        Args:
            query: User's question
            additional_context: Additional context to include in prompt
            extracted_data: Structured bill data (dict with keys like 'energijos_kaina', 'suvartojimas', etc.)
            
        Returns:
            Generated response in Lithuanian
        """
        context_parts = []
        
        if self.document_contexts and self.document_embeddings is not None:
            try:
                relevant_sections = self.embedding_generator.retrieve_relevant_sections(
                    query, 
                    self.document_contexts,
                    self.document_embeddings,
                    top_k=3
                )
                
                if relevant_sections:
                    context_parts.append("\n\n".join([
                        f"[Kontekstas {i+1}]: {section[:500]}" 
                        for i, (section, score) in enumerate(relevant_sections)
                    ]))
            except Exception as e:
                pass
        
        if additional_context:
            context_parts.append(f"[Įkelta sąskaita]:\n{additional_context[:1000]}")
        
        if extracted_data:
            data_summary = []
            if extracted_data.get('suvartojimas'):
                data_summary.append(f"Suvartojimas: {extracted_data['suvartojimas']:.2f} kWh")
            if extracted_data.get('energijos_kaina'):
                data_summary.append(f"Energijos kaina: {extracted_data['energijos_kaina']:.2f} €")
            if extracted_data.get('skirstymas'):
                data_summary.append(f"Skirstymas: {extracted_data['skirstymas']:.2f} €")
            if extracted_data.get('perdavimo_paslaugos'):
                data_summary.append(f"Perdavimo paslaugos: {extracted_data['perdavimo_paslaugos']:.2f} €")
            if extracted_data.get('pvm'):
                data_summary.append(f"PVM: {extracted_data['pvm']:.2f} €")
            if extracted_data.get('viso'):
                data_summary.append(f"Viso mokėti: {extracted_data['viso']:.2f} €")
            
            if data_summary:
                context_parts.append(f"[Sąskaitos duomenys]:\n" + "\n".join(data_summary))
        
        context_text = "\n\n".join(context_parts) if context_parts else "Nėra konteksto apie sąskaitą."
        
        if self.client:
            try:
                response = self._generate_with_llm(query, context_text, extracted_data)
                if response and len(response.strip()) > 10:
                    return response
                else:
                    return self._generate_fallback_response(query, extracted_data)
            except Exception as e:
                return self._generate_fallback_response(query, extracted_data)
        else:
            return self._generate_fallback_response(query, extracted_data)
    
    def _generate_with_llm(self, query: str, context: str, extracted_data: dict = None) -> str:
        """Generate response using OpenAI/Groq LLM."""
        system_prompt = """Tu esi profesionalus elektros sąskaitų ekspertas ir asistentas. Tavo užduotis yra atsakyti į klausimus apie elektros sąskaitas aiškiai, išsamiai ir naudingai lietuvių kalba.

SVARBU:
- Jei vartotojas klausia apie sąskaitą (pvz. "Kokia mano sąskaita?", "Kokia lapkričio sąskaita?"), tu TURI pateikti VISĄ SĄSKAITOS INFORMACIJĄ su visais duomenimis
- Naudok VISUS prieinamus duomenis: suvartojimas, energijos kaina, skirstymas, perdavimo paslaugos, PVM, viso suma
- Atsakymai turi būti išsamūs, su konkretiais skaičiais
- Jei klausiama apie konkretų mėnesį ar periodą, pateik duomenis iš to periodo
- Formatavimas: naudok aiškų, struktūruotą formatą su skaičiais ir vienetais

Atsakymo formatas sąskaitos klausimams:
- Pateik visą sąskaitos apžvalgą
- Suvartojimas (kWh)
- Energijos kaina (€)
- Skirstymo paslauga (€)
- Perdavimo paslaugos (€)
- PVM (€)
- Viso mokėti (€)
- Papildoma analizė (jei reikia)"""

        data_section = ""
        if extracted_data:
            data_lines = []
            if extracted_data.get('suvartojimas'):
                data_lines.append(f"• Suvartojimas: {extracted_data['suvartojimas']:.2f} kWh")
                if extracted_data.get('energijos_kaina'):
                    tarifas = extracted_data['energijos_kaina'] / extracted_data['suvartojimas']
                    data_lines.append(f"  (Tarifas: {tarifas:.4f} €/kWh)")
            
            if extracted_data.get('energijos_kaina'):
                data_lines.append(f"• Energijos kaina: {extracted_data['energijos_kaina']:.2f} €")
            
            if extracted_data.get('skirstymas'):
                data_lines.append(f"• Skirstymo paslauga: {extracted_data['skirstymas']:.2f} €")
            
            if extracted_data.get('perdavimo_paslaugos'):
                data_lines.append(f"• Perdavimo paslaugos: {extracted_data['perdavimo_paslaugos']:.2f} €")
            
            if extracted_data.get('pvm'):
                data_lines.append(f"• PVM (21%): {extracted_data['pvm']:.2f} €")
            
            if extracted_data.get('viso'):
                data_lines.append(f"• **Viso mokėti: {extracted_data['viso']:.2f} €**")
            
            if data_lines:
                data_section = "\n\n[SĄSKAITOS DUOMENYS]:\n" + "\n".join(data_lines) + "\n"

        user_prompt = f"""Kontekstas apie elektros sąskaitas:
{context}
{data_section}

Vartotojo klausimas: {query}

Atsakyk į klausimą IŠSAMIai, naudodamas VISUS prieinamus duomenis. Jei klausiama apie sąskaitą, pateik VISĄ informaciją:"""

        model = "gpt-3.5-turbo" if not self.use_groq else "llama-3.1-70b-versatile"
        
        try:
            response = self.client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                max_tokens=600,
                temperature=0.3,
                timeout=30
            )
            
            content = response.choices[0].message.content.strip()
            if content and len(content) > 20:
                return content
            else:
                return self._generate_fallback_response(query, extracted_data)
        except Exception as e:
            return self._generate_fallback_response(query, extracted_data)
    
    def _generate_fallback_response(self, query: str, extracted_data: dict = None) -> str:
        """Fallback rule-based responses when LLM is unavailable."""
        query_lower = query.lower()
        
        if extracted_data and any(word in query_lower for word in ["sąskaita", "lapkričio", "spalio", "sausio", "vasario", "kovo", "balandžio", "gegužės", "birželio", "liepos", "rugpjūčio", "rugsėjo", "gruodžio", "mėnesio", "mėnuo"]):
            return self._format_full_bill_response(extracted_data)
        
        if extracted_data:
            if any(word in query_lower for word in ["suvartojimas", "suvartota", "kiek energijos", "kiek kwh"]):
                if extracted_data.get('suvartojimas'):
                    return f"Jūsų suvartojimas: **{extracted_data['suvartojimas']:.2f} kWh**\n\nTai rodo, kiek energijos jūs suvartojote per faktūravimo laikotarpį."
            
            if any(word in query_lower for word in ["energijos kaina", "kiek kainavo", "energijos suma"]):
                if extracted_data.get('energijos_kaina'):
                    suvartojimas = extracted_data.get('suvartojimas', 0)
                    if suvartojimas > 0:
                        tarifas = extracted_data['energijos_kaina'] / suvartojimas
                        return f"**Energijos kaina: {extracted_data['energijos_kaina']:.2f} €**\n\nSuvartojimas: {suvartojimas:.2f} kWh\nTarifas: {tarifas:.4f} €/kWh"
                    else:
                        return f"**Energijos kaina: {extracted_data['energijos_kaina']:.2f} €**"
            
            if any(word in query_lower for word in ["pvm", "mokestis", "mokesčio"]):
                if extracted_data.get('pvm'):
                    return f"**PVM (priedo vertės mokestis): {extracted_data['pvm']:.2f} € (21%)**\n\nJis skaičiuojamas nuo visos sąskaitos sumos be PVM."
                else:
                    return "PVM (priedo vertės mokestis) elektros sąskaitose yra 21%. Jis skaičiuojamas nuo visos sąskaitos sumos be PVM."
            
            if any(word in query_lower for word in ["skirstymas", "skirstymo"]):
                if extracted_data.get('skirstymas'):
                    return f"**Skirstymo paslauga: {extracted_data['skirstymas']:.2f} €**\n\nTai mokestis už elektros perdavimą per vietinį tinklą."
                else:
                    return "Skirstymo paslauga - tai mokestis už elektros perdavimą per vietinį tinklą. Jis priklauso nuo suvartoto energijos kiekio."
            
            if any(word in query_lower for word in ["perdavimo", "perdavimas"]):
                if extracted_data.get('perdavimo_paslaugos'):
                    return f"**Perdavimo paslaugos: {extracted_data['perdavimo_paslaugos']:.2f} €**\n\nTai mokestis už energijos perdavimą per aukštos įtampos tinklą."
            
            if any(word in query_lower for word in ["viso", "bendra", "suma", "kiek mokėti"]):
                return self._format_full_bill_response(extracted_data)
        
        if any(word in query_lower for word in ["pvm", "mokestis", "mokesčio"]):
            return "PVM (priedo vertės mokestis) elektros sąskaitose paprastai yra 21%. Jis skaičiuojamas nuo visos sąskaitos sumos be PVM."
        
        elif any(word in query_lower for word in ["skirstymas", "skirstymo"]):
            return "Skirstymo paslauga - tai mokestis už elektros perdavimą per vietinį tinklą. Jis priklauso nuo suvartoto energijos kiekio."
        
        elif any(word in query_lower for word in ["kaina", "kiek", "kiekis", "tarifas"]):
            return "Elektros kaina priklauso nuo tarifo ir suvartoto energijos kiekio (kWh). Vidutinė kaina yra apie 0.10-0.15 €/kWh. Įkelkite sąskaitą, kad gautumėte konkretų atsakymą."
        
        elif any(word in query_lower for word in ["suvartojimas", "suvartota"]):
            return "Suvartojimas matuojamas kilovatvalandėmis (kWh). Jį matuoja jūsų elektrinis skaitiklis. Įkelkite sąskaitą, kad pamatytumėte savo suvartojimą."
        
        elif any(word in query_lower for word in ["ką", "koks", "ką reiškia"]):
            return "Prašau užduoti konkretesnį klausimą. Galiu atsakyti apie: suvartojimą (kWh), energijos kainą, skirstymo paslaugą, perdavimo paslaugas, PVM, bendrą sumą. Įkelkite sąskaitą, kad gautumėte tikslius duomenis."
        
        else:
            if extracted_data:
                return self._format_full_bill_response(extracted_data)
            else:
                return f"Atsiprašau, bet negaliu pilnai atsakyti į klausimą \"{query}\" be papildomos informacijos. Prašau įkelti elektros sąskaitą arba užduoti konkretesnį klausimą apie sąskaitos komponentus (energijos kaina, skirstymas, PVM, suvartojimas, ir kt.)."
    
    def _format_full_bill_response(self, extracted_data: dict) -> str:
        """Format full bill response with all available data."""
        if not extracted_data:
            return "Sąskaitos duomenys nepasiekiami."
        
        parts = ["**JŪSŲ ELEKTROS SĄSKAITA:**\n"]
        
        if extracted_data.get('suvartojimas'):
            parts.append(f"• **Suvartojimas:** {extracted_data['suvartojimas']:.2f} kWh")
            if extracted_data.get('energijos_kaina'):
                tarifas = extracted_data['energijos_kaina'] / extracted_data['suvartojimas']
                parts.append(f"  (Tarifas: {tarifas:.4f} €/kWh)")
        
        if extracted_data.get('energijos_kaina'):
            parts.append(f"• **Energijos kaina:** {extracted_data['energijos_kaina']:.2f} €")
        
        if extracted_data.get('skirstymas'):
            parts.append(f"• **Skirstymo paslauga:** {extracted_data['skirstymas']:.2f} €")
        
        if extracted_data.get('perdavimo_paslaugos'):
            parts.append(f"• **Perdavimo paslaugos:** {extracted_data['perdavimo_paslaugos']:.2f} €")
        
        if extracted_data.get('pvm'):
            parts.append(f"• **PVM (21%):** {extracted_data['pvm']:.2f} €")
        
        if extracted_data.get('viso'):
            parts.append(f"\n**🔵 VISO MOKĖTI: {extracted_data['viso']:.2f} €**")
        
        return "\n".join(parts)


