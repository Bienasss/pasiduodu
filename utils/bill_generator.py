"""
Bill Generator Module

Generates realistic electricity bills from consumption data.
Provides alternatives to PDF upload for users without actual bills.
"""

from typing import Dict, Optional
import random
from datetime import datetime, timedelta


def generate_bill_from_consumption(
    suvartojimas_kwh: float,
    month: Optional[str] = None,
    year: Optional[int] = None
) -> str:
    """
    Generate bill text from consumption data.
    
    Args:
        suvartojimas_kwh: Consumption in kWh
        month: Month name (e.g., "2024-01")
        year: Year
        
    Returns:
        Generated bill text in Lithuanian
    """
    if month is None:
        last_month = datetime.now() - timedelta(days=30)
        month = last_month.strftime("%Y-%m")
    
    tarifas = round(random.uniform(0.10, 0.15), 4)
    energijos_kaina = round(suvartojimas_kwh * tarifas, 2)
    
    skirstymas = round(energijos_kaina * 0.35, 2)
    perdavimo_paslaugos = round(energijos_kaina * 0.18, 2)
    
    suma_be_pvm = energijos_kaina + skirstymas + perdavimo_paslaugos
    pvm = round(suma_be_pvm * 0.21, 2)
    viso = round(suma_be_pvm + pvm, 2)
    
    month_name = _get_month_name(month)
    
    bill_text = f"""ELEKTROS SĄSKAITA-FAKTŪRA

Sąskaitos numeris: INV-{month.replace('-', '')}-{random.randint(1000, 9999)}
Laikotarpis: {month}-01 - {_get_month_end(month)}

SUVARTOJIMAS
Suvartota energija: {suvartojimas_kwh:.2f} kWh

KAINA
Elektros kaina ({tarifas:.4f} €/kWh): {energijos_kaina:.2f} €
Skirstymo paslauga: {skirstymas:.2f} €
Perdavimo paslaugos: {perdavimo_paslaugos:.2f} €

Iš viso be PVM: {suma_be_pvm:.2f} €
PVM (21%): {pvm:.2f} €

VISO MOKĖTI: {viso:.2f} €

Sąskaitos data: {datetime.now().strftime("%Y-%m-%d")}
"""
    return bill_text


def generate_bill_from_fizasm_data(
    apskaitos_men: str,
    suvartota_kwh: float,
    leistina_galia_kw: Optional[float] = None
) -> str:
    """
    Generate bill from FizAsmElektraSuvartojimas data.
    
    Args:
        apskaitos_men: Billing month (YYYY-MM-DD format)
        suvartota_kwh: Consumption in kWh
        leistina_galia_kw: Allowed power in kW
        
    Returns:
        Generated bill text
    """
    month = apskaitos_men[:7] if apskaitos_men else datetime.now().strftime("%Y-%m")
    return generate_bill_from_consumption(suvartota_kwh, month)


def _get_month_name(month_str: str) -> str:
    """Convert YYYY-MM to month name."""
    months = {
        "01": "Sausis", "02": "Vasaris", "03": "Kovas",
        "04": "Balandis", "05": "Gegužė", "06": "Birželis",
        "07": "Liepa", "08": "Rugpjūtis", "09": "Rugsėjis",
        "10": "Spalis", "11": "Lapkritis", "12": "Gruodis"
    }
    try:
        month_num = month_str.split("-")[1] if "-" in month_str else month_str[-2:]
        return months.get(month_num, "Mėnuo")
    except:
        return "Mėnuo"


def _get_month_end(month_str: str) -> str:
    """Get last day of month."""
    try:
        year, month = map(int, month_str.split("-"))
        if month == 12:
            last_day = 31
        elif month in [4, 6, 9, 11]:
            last_day = 30
        elif month == 2:
            last_day = 29 if year % 4 == 0 else 28
        else:
            last_day = 31
        return f"{year}-{month:02d}-{last_day}"
    except:
        return f"{month_str}-28"


def create_sample_bills_list(count: int = 5) -> list:
    """
    Create list of sample bills for selection.
    
    Args:
        count: Number of sample bills to generate
        
    Returns:
        List of tuples (bill_text, description)
    """
    samples = []
    base_consumption = [250, 320, 380, 420, 500]
    
    for i, consumption in enumerate(base_consumption[:count]):
        month = datetime.now() - timedelta(days=30 * (i + 1))
        month_str = month.strftime("%Y-%m")
        bill_text = generate_bill_from_consumption(consumption, month_str)
        desc = f"{_get_month_name(month_str)} {month.year} - {consumption} kWh"
        samples.append((bill_text, desc))
    
    return samples


def create_yearly_sample_bills() -> list:
    """
    Create sample bills for years 2023, 2024, 2025.
    
    Returns:
        List of dicts with bill_text, description, year, month, consumption
    """
    yearly_bills = []
    
    years = [2023, 2024, 2025]
    base_consumptions = {
        2023: [280, 290, 300, 310, 320, 330, 340, 350, 360, 370, 380, 390],
        2024: [390, 400, 410, 400, 390, 380, 370, 360, 350, 340, 330, 320],
        2025: [320, 310, 300, 290, 280, 270, 280, 290, 300, 310, 320, 330]
    }
    
    for year in years:
        consumptions = base_consumptions.get(year, [350] * 12)
        for month_num in range(1, 13):
            consumption = consumptions[month_num - 1] + (year % 10)
            month_str = f"{year}-{month_num:02d}"
            bill_text = generate_bill_from_consumption(consumption, month_str)
            month_name = _get_month_name(month_str)
            desc = f"{month_name} {year} - {consumption} kWh"
            
            yearly_bills.append({
                'bill_text': bill_text,
                'description': desc,
                'year': year,
                'month': month_num,
                'month_name': month_name,
                'consumption': consumption,
                'date': f"{year}-{month_num:02d}"
            })
    
    return yearly_bills

