"""
Data Loading and Preparation - Handles dataset loading and preprocessing
"""
import pandas as pd
from typing import Tuple, List, Dict, Any
from config.settings import SAMPLE_SIZE, RANDOM_STATE


class DataLoader:
    """Handles data loading and preprocessing"""
    
    @staticmethod
    def load_medical_qa(filepath: str) -> pd.DataFrame:
        """Load and prepare medical Q&A dataset"""
        df = pd.read_csv(filepath)
        df = df.sample(SAMPLE_SIZE, random_state=RANDOM_STATE).reset_index(drop=True)
        
        # Combine text fields
        df['combined_text'] = (
            "Question: " + df['Question'].astype(str) + ". " +
            "Answer: " + df['Answer'].astype(str) + ". " +
            "Type: " + df['qtype'].astype(str) + ". "
        )
        
        return df
    
    @staticmethod
    def load_medical_device(filepath: str) -> pd.DataFrame:
        """Load and prepare medical device dataset"""
        df = pd.read_csv(filepath)
        df = df.sample(SAMPLE_SIZE, random_state=RANDOM_STATE).reset_index(drop=True)
        
        # Combine text fields
        df['combined_text'] = (
            "Device Name: " + df['Device_Name'].astype(str) + ". " +
            "Model: " + df['Model_Number'].astype(str) + ". " +
            "Manufacturer: " + df['Manufacturer'].astype(str) + ". " +
            "Indications: " + df['Indications_for_Use'].astype(str) + ". " +
            "Contraindications: " + df['Contraindications'].fillna('None').astype(str)
        )
        
        return df
    
    @staticmethod
    def prepare_for_vector_store(df: pd.DataFrame) -> Tuple[List[str], List[Dict]]:
        """Prepare dataframe for vector store ingestion"""
        documents = df['combined_text'].tolist()
        
        # Create metadata for each document
        metadatas = []
        for idx, row in df.iterrows():
            metadata = {col: str(row[col]) for col in df.columns if col != 'combined_text'}
            metadatas.append(metadata)
        
        return documents, metadatas


def load_and_prepare_data(
    qa_filepath: str,
    device_filepath: str
) -> Tuple[Tuple[List[str], List[Dict]], Tuple[List[str], List[Dict]]]:
    """Load and prepare both datasets"""
    loader = DataLoader()
    
    # Load Medical Q&A
    df_qa = loader.load_medical_qa(qa_filepath)
    qa_docs, qa_meta = loader.prepare_for_vector_store(df_qa)
    
    # Load Medical Device
    df_device = loader.load_medical_device(device_filepath)
    device_docs, device_meta = loader.prepare_for_vector_store(df_device)
    
    return (qa_docs, qa_meta), (device_docs, device_meta)
