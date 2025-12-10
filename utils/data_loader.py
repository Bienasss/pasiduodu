"""
Duomenų įkėlimo modulis iš CSV ir Excel failų

Šis modulis skaito elektros suvartojimo duomenis iš:
- vartojimas_generacija_*.csv / .parquet failų
- objektai.xlsx failo
- Susieja objektus su suvartojimo duomenimis
"""

import pandas as pd
import os
from pathlib import Path
from typing import Dict, Optional, List, Tuple
import glob


class ElectricityDataLoader:
    """Įkelia ir apdoroja elektros suvartojimo duomenis."""
    
    def __init__(self, data_dir: Optional[str] = None):
        """
        Inicializuoti duomenų įkėlimo klasę.
        
        Args:
            data_dir: Kelias į data/ katalogą (jei None, naudoja esamą katalogą)
        """
        if data_dir is None:
            current_file = Path(__file__).resolve()
            project_root = current_file.parent.parent
            self.data_dir = project_root / "data"
        else:
            self.data_dir = Path(data_dir)
        
        self.objects_df: Optional[pd.DataFrame] = None
        self.consumption_df: Optional[pd.DataFrame] = None
        self.fizasm_df: Optional[pd.DataFrame] = None
        self._load_objects()
        self._load_consumption_data()
        self._load_fizasm_data()
    
    def _load_objects(self):
        """Įkelti objektų duomenis iš objektai.xlsx."""
        objects_file = self.data_dir / "objektai.xlsx"
        if objects_file.exists():
            try:
                self.objects_df = pd.read_excel(objects_file)
                date_cols = ['gv_nuo', 'kaupiklis_nuo']
                for col in date_cols:
                    if col in self.objects_df.columns:
                        self.objects_df[col] = pd.to_datetime(
                            self.objects_df[col], 
                            errors='coerce'
                        )
            except Exception as e:
                print(f"Klaida įkeliant objektai.xlsx: {e}")
                self.objects_df = None
        else:
            print(f"Failas nerastas: {objects_file}")
    
    def _load_consumption_data(self):
        """Įkelti suvartojimo duomenis iš parquet arba CSV failų."""
        parquet_file = self.data_dir / "vartojimas_generacija_visi_objektai.parquet"
        if parquet_file.exists():
            try:
                self.consumption_df = pd.read_parquet(parquet_file)
                self.consumption_df['date_time'] = pd.to_datetime(
                    self.consumption_df['date_time']
                )
                print(f"Įkelta {len(self.consumption_df):,} įrašų iš parquet failo")
                return
            except Exception as e:
                print(f"Klaida skaitant parquet failą: {e}")
        
        csv_files = list(self.data_dir.glob("vartojimas_generacija_objektai_*.csv"))
        if csv_files:
            try:
                dfs = []
                for csv_file in csv_files:
                    df = pd.read_csv(csv_file)
                    dfs.append(df)
                
                if dfs:
                    self.consumption_df = pd.concat(dfs, ignore_index=True)
                    self.consumption_df['date_time'] = pd.to_datetime(
                        self.consumption_df['date_time']
                    )
                    print(f"Įkelta {len(self.consumption_df):,} įrašų iš {len(csv_files)} CSV failų")
            except Exception as e:
                print(f"Klaida skaitant CSV failus: {e}")
                self.consumption_df = None
        else:
            print("Nerasta suvartojimo duomenų failų")
    
    def _load_fizasm_data(self, sample_size: int = 10000):
        """Įkelti FizAsmElektraSuvartojimas.csv duomenis (chunked, sample only due to size)."""
        fizasm_file = self.data_dir / "FizAsmElektraSuvartojimas.csv"
        if fizasm_file.exists():
            try:
                chunk_size = 10000
                chunks = []
                total_rows = 0
                
                for chunk in pd.read_csv(fizasm_file, chunksize=chunk_size, low_memory=False):
                    chunks.append(chunk)
                    total_rows += len(chunk)
                    if total_rows >= sample_size:
                        break
                
                if chunks:
                    self.fizasm_df = pd.concat(chunks, ignore_index=True)
                    if 'apskaitos_men' in self.fizasm_df.columns:
                        self.fizasm_df['apskaitos_men'] = pd.to_datetime(
                            self.fizasm_df['apskaitos_men'], 
                            errors='coerce'
                        )
                    print(f"Įkelta {len(self.fizasm_df):,} įrašų iš FizAsmElektraSuvartojimas.csv (sample)")
            except Exception as e:
                print(f"Klaida skaitant FizAsmElektraSuvartojimas.csv: {e}")
                self.fizasm_df = None
        else:
            print("FizAsmElektraSuvartojimas.csv nerastas")
    
    def get_fizasm_bills(self, limit: int = 10) -> List[Dict]:
        """
        Gauti sąskaitų duomenis iš FizAsm duomenų.
        
        Args:
            limit: Maksimalus įrašų skaičius
            
        Returns:
            Sąrašas sąskaitų duomenų
        """
        if self.fizasm_df is None or self.fizasm_df.empty:
            return []
        
        df = self.fizasm_df.copy()
        
        if 'suvartota_kwh' not in df.columns or 'apskaitos_men' not in df.columns:
            return []
        
        df = df[df['suvartota_kwh'].notna() & (df['suvartota_kwh'] > 0)]
        df = df.head(limit)
        
        bills = []
        for _, row in df.iterrows():
            bills.append({
                'apskaitos_men': str(row.get('apskaitos_men', ''))[:10] if pd.notna(row.get('apskaitos_men')) else '',
                'suvartota_kwh': float(row.get('suvartota_kwh', 0)),
                'leistina_galia_kw': float(row.get('leistina_galia_kw', 0)) if pd.notna(row.get('leistina_galia_kw')) else None,
                'objekto_savivaldybe': str(row.get('objekto_savivaldybe', '')),
                'objekto_id': str(row.get('objekto_id', ''))
            })
        
        return bills
    
    def get_object_info(self, obj_id: int) -> Optional[Dict]:
        """
        Gauti objekto informaciją.
        
        Args:
            obj_id: Objekto ID
            
        Returns:
            Žodynas su objekto informacija arba None
        """
        if self.objects_df is None:
            return None
        
        obj_data = self.objects_df[self.objects_df['obj_id'] == obj_id]
        if obj_data.empty:
            return None
        
        return obj_data.iloc[0].to_dict()
    
    def get_consumption_by_month(
        self, 
        obj_id: Optional[int] = None,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None
    ) -> pd.DataFrame:
        """
        Gauti mėnesinį suvartojimą.
        
        Args:
            obj_id: Objekto ID (jei None, grąžina visų objektų duomenis)
            start_date: Pradžios data (YYYY-MM-DD)
            end_date: Pabaigos data (YYYY-MM-DD)
            
        Returns:
            DataFrame su mėnesiniais duomenimis
        """
        if self.consumption_df is None:
            return pd.DataFrame()
        
        df = self.consumption_df.copy()
        
        if obj_id is not None:
            df = df[df['obj_id'] == obj_id]
        
        if start_date:
            df = df[df['date_time'] >= start_date]
        if end_date:
            df = df[df['date_time'] <= end_date]
        
        df['year_month'] = df['date_time'].dt.to_period('M')
        
        monthly = df.groupby('year_month').agg({
            'v_kwh': 'sum',
            'g_kwh': 'sum',
            'obj_id': 'count'
        }).reset_index()
        
        monthly['year_month'] = monthly['year_month'].astype(str)
        monthly.columns = ['mėnuo', 'suvartojimas_kwh', 'generacija_kwh', 'įrašų_skaičius']
        
        return monthly
    
    def get_average_consumption(self) -> Dict:
        """
        Gauti vidutinį suvartojimą visų objektų.
        
        Returns:
            Žodynas su statistikomis
        """
        if self.consumption_df is None:
            return {}
        
        daily = self.consumption_df.groupby(
            [self.consumption_df['date_time'].dt.date, 'obj_id']
        ).agg({
            'v_kwh': 'sum',
            'g_kwh': 'sum'
        }).reset_index()
        
        monthly = self.get_consumption_by_month()
        
        return {
            'vidutinis_dienos_suvartojimas_kwh': daily['v_kwh'].mean(),
            'vidutinis_mėnesio_suvartojimas_kwh': monthly['suvartojimas_kwh'].mean() if not monthly.empty else 0,
            'viso_objektų': self.objects_df['obj_id'].nunique() if self.objects_df is not None else 0,
            'duomenų_periodas': {
                'nuo': str(self.consumption_df['date_time'].min()),
                'iki': str(self.consumption_df['date_time'].max())
            }
        }
    
    def get_consumption_for_chatbot_context(self) -> str:
        """
        Generuoti tekstą chatbot kontekstui apie duomenis.
        
        Returns:
            Tekstas apie duomenis lietuvių kalba
        """
        if self.consumption_df is None or self.objects_df is None:
            return "Duomenys nepasiekiami."
        
        stats = self.get_average_consumption()
        
        text = f"""
Realūs Vilniaus buitinių vartotojų elektros suvartojimo duomenys:
- Viso objektų: {stats.get('viso_objektų', 0)}
- Duomenų periodas: {stats.get('duomenų_periodas', {}).get('nuo', 'N/A')} iki {stats.get('duomenų_periodas', {}).get('iki', 'N/A')}
- Vidutinis dienos suvartojimas: {stats.get('vidutinis_dienos_suvartojimas_kwh', 0):.2f} kWh
- Vidutinis mėnesio suvartojimas: {stats.get('vidutinis_mėnesio_suvartojimas_kwh', 0):.2f} kWh
- Duomenys apima 15 minučių intervalo matavimus
- Kiekvienas įrašas rodo suvartojimą (v_kwh) ir generaciją (g_kwh)
"""
        return text.strip()
    
    def get_objects_list(self, limit: int = 10) -> List[Dict]:
        """
        Gauti objektų sąrašą.
        
        Args:
            limit: Maksimalus objektų skaičius
            
        Returns:
            Objektų sąrašas
        """
        if self.objects_df is None:
            return []
        
        objects = self.objects_df.head(limit).to_dict('records')
        return objects

