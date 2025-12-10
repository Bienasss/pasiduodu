"""
Natural Language Generation (NLG) Module for Monthly Reports

This module generates human-readable Lithuanian reports from extracted bill data.
Uses LLM to create summaries, insights, and recommendations.

Academic justification:
- NLG is ideal for automated report generation
- Transforms structured data into natural language
- Provides actionable insights for users
- Enables personalized energy consumption guidance
"""

import os
from typing import Dict, Optional
from openai import OpenAI


class NLGReportGenerator:
    """Generates natural language reports from electricity bill data."""
    
    def __init__(self, api_key: Optional[str] = None, use_groq: bool = False):
        """
        Initialize NLG generator with LLM client.
        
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
    
    def generate_monthly_report(
        self, 
        extracted_data: Dict[str, float],
        previous_month_data: Optional[Dict[str, float]] = None
    ) -> str:
        """
        Generate monthly summary report in Lithuanian.
        
        Args:
            extracted_data: Dictionary with current month's bill components
            previous_month_data: Optional dictionary with previous month's data for comparison
            
        Returns:
            Generated report text in Lithuanian
        """
        if self.client:
            try:
                return self._generate_with_llm(extracted_data, previous_month_data)
            except Exception as e:
                return self._generate_fallback_report(extracted_data, previous_month_data)
        else:
            return self._generate_fallback_report(extracted_data, previous_month_data)
    
    def _generate_with_llm(
        self, 
        current_data: Dict[str, float],
        previous_data: Optional[Dict[str, float]]
    ) -> str:
        """Generate report using LLM."""
        
        # Prepare data summary
        total = current_data.get("viso", 0) or sum([
            current_data.get("energijos_kaina", 0) or 0,
            current_data.get("skirstymas", 0) or 0,
            current_data.get("perdavimo_paslaugos", 0) or 0,
            current_data.get("pvm", 0) or 0
        ])
        
        consumption = current_data.get("suvartojimas", 0)
        
        data_summary = f"""
Einamasis mėnuo:
- Suvartojimas: {consumption:.2f} kWh
- Bendra suma: {total:.2f} €
- Energijos kaina: {current_data.get('energijos_kaina', 0) or 0:.2f} €
- Skirstymas: {current_data.get('skirstymas', 0) or 0:.2f} €
- Perdavimo paslaugos: {current_data.get('perdavimo_paslaugos', 0) or 0:.2f} €
- PVM: {current_data.get('pvm', 0) or 0:.2f} €
"""
        
        if previous_data:
            prev_total = previous_data.get("viso", 0) or 0
            change = total - prev_total
            change_pct = (change / prev_total * 100) if prev_total > 0 else 0
            data_summary += f"""
Praėjęs mėnuo: {prev_total:.2f} €
Pokytis: {change:+.2f} € ({change_pct:+.1f}%)
"""
        
        prompt = f"""Sukurk profesionalų mėnesio ataskaitą apie elektros suvartojimą lietuviškai.

Duomenys:
{data_summary}

Ataskaitoje turėtų būti:
1. Trumpas santrauka
2. Didžiausias kaštų komponentas
3. Mėnuo prieš mėnesį palyginimas (jei yra)
4. Rekomendacijos, kaip sumažinti suvartojimą
5. Aiškūs veiksmai

Ataskaita turi būti aiški, profesionali ir veiksminga. Pradėk nuo "MĖNESIO ATASKAITA" antraštės."""

        model = "gpt-3.5-turbo" if not self.use_groq else "llama-3.1-70b-versatile"
        
        response = self.client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": "Tu esi energijos efektyvumo ekspertas, kuris rašo aiškias ir naudingas ataskaitas."},
                {"role": "user", "content": prompt}
            ],
            max_tokens=500,
            temperature=0.7
        )
        
        return response.choices[0].message.content.strip()
    
    def _generate_fallback_report(
        self,
        current_data: Dict[str, float],
        previous_data: Optional[Dict[str, float]]
    ) -> str:
        """Generate rule-based report when LLM is unavailable."""
        
        total = current_data.get("viso", 0) or sum([
            current_data.get("energijos_kaina", 0) or 0,
            current_data.get("skirstymas", 0) or 0,
            current_data.get("perdavimo_paslaugos", 0) or 0,
            current_data.get("pvm", 0) or 0
        ])
        
        consumption = current_data.get("suvartojimas", 0) or 350
        
        components = {
            "Energijos kaina": current_data.get("energijos_kaina", 0) or 0,
            "Skirstymas": current_data.get("skirstymas", 0) or 0,
            "Perdavimo paslaugos": current_data.get("perdavimo_paslaugos", 0) or 0,
        }
        biggest_component = max(components.items(), key=lambda x: x[1])
        
        report = f"""MĖNESIO ATASKAITA

1. SANTRAUKA
Jūsų mėnesio elektros sąskaita siekia {total:.2f} €. Suvartojote {consumption:.2f} kWh elektros energijos.

2. DIDŽIAUSIAS KAŠTŲ KOMPONENTAS
Didžiausia sąskaitos dalis - {biggest_component[0]}: {biggest_component[1]:.2f} € ({biggest_component[1]/total*100:.1f}% visos sumos).

3. MĖNUO PRIEŠ MĖNESĮ PALYGINIMAS"""
        
        if previous_data:
            prev_total = previous_data.get("viso", 0) or 0
            change = total - prev_total
            change_pct = (change / prev_total * 100) if prev_total > 0 else 0
            if change > 0:
                report += f"\nJūsų sąskaita padidėjo {change:.2f} € ({change_pct:.1f}%) lyginant su praėjusiu mėnesiu."
            else:
                report += f"\nJūsų sąskaita sumažėjo {abs(change):.2f} € ({abs(change_pct):.1f}%) lyginant su praėjusiu mėnesiu. Puiku!"
        else:
            report += "\nPraėjusių mėnesių duomenų nėra palyginimui."
        
        report += f"""

4. REKOMENDACIJOS SUMAŽINTI SUVARTOJIMĄ
- Naudokite LED lemputes vietoj tradicinių (sutaupysite iki 80% elektros)
- Išjunkite įrenginius visiškai, nenaudokite budėjimo režimo
- Naudokite energijos klasės A+++ prietaisus
- Sumažinkite šildymo/skykymo temperatūrą 1-2 laipsniais
- Naudokite energetiškai efektyvius būdus vėdinimui

5. VEIKSMŲ PLANAS
- Patikrinkite elektros prietaisų efektyvumą
- Svarstykite apie energijos auditą
- Stebėkite suvartojimą kasdien (įdiegkite energijos stebėjimo aplikaciją)"""
        
        return report


