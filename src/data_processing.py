# src/data_processing.py

import pandas as pd
from sklearn.preprocessing import LabelEncoder

def load_data(filepath: str) -> pd.DataFrame:
    """Load dataset Hotel Booking Demand"""
    df = pd.read_csv(filepath)
    print(f"✅ Data loaded successfully with shape: {df.shape}")
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Membersihkan missing values dan data yang tidak konsisten"""
    print("🧹 Cleaning data...")
    print(f"Initial shape: {df.shape}")
    print(f"Missing values:\n{df.isnull().sum()}")
    
    # Isi missing values (hanya kolom 'country' yang punya missing value)
    if 'country' in df.columns and df['country'].isnull().sum() > 0:
        df['country'] = df['country'].fillna('Unknown')
        print(f"✅ Filled {df['country'].isnull().sum()} missing values in 'country'")
    
    # Isi missing values untuk kolom lain (jika ada)
    for col in df.columns:
        if df[col].isnull().sum() > 0:
            if df[col].dtype == "object":
                df[col] = df[col].fillna(df[col].mode()[0] if not df[col].mode().empty else 'Unknown')
            else:
                df[col] = df[col].fillna(df[col].median())
    
    # Hapus duplikat
    before_drop = len(df)
    df = df.drop_duplicates()
    print(f"✅ Removed {before_drop - len(df)} duplicate rows")
    
    print(f"✅ Data cleaned. New shape: {df.shape}")
    return df


def feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    """Melakukan feature engineering sederhana"""
    print("🔧 Engineering features...")
    
    # Dataset ini sudah sangat simple, jadi kita hanya encode kategorikal
    # Encode kolom kategori yang ada di dataset
    categorical_cols = ["country", "market_segment", "deposit_type", 
                        "customer_type", "reserved_room_type"]
    
    le = LabelEncoder()
    for col in categorical_cols:
        if col in df.columns:
            print(f"  Encoding {col}...")
            df[col] = le.fit_transform(df[col].astype(str))
    
    print("✅ Feature engineering completed")
    print(f"Final shape: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")
    return df