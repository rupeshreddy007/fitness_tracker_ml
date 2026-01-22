"""
Utility functions for the Fitness Tracker project.
Provides common functionality used across multiple modules.
"""

import logging
import sys
from pathlib import Path
from typing import Optional
import pandas as pd
import numpy as np


def setup_logger(name: str, log_level: str = "INFO") -> logging.Logger:
    """
    Set up a logger with consistent formatting.
    
    Args:
        name: Name of the logger (usually __name__)
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
    
    Returns:
        Configured logger instance
    """
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, log_level.upper()))
    
    # Only add handler if none exist (avoid duplicate logs)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setLevel(getattr(logging, log_level.upper()))
        
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    
    return logger


def ensure_dir(directory: Path) -> None:
    """
    Create directory if it doesn't exist.
    
    Args:
        directory: Path to directory
    """
    directory.mkdir(parents=True, exist_ok=True)


def validate_dataframe(df: pd.DataFrame, 
                       required_columns: list,
                       logger: Optional[logging.Logger] = None) -> bool:
    """
    Validate that a DataFrame contains required columns and has data.
    
    Args:
        df: DataFrame to validate
        required_columns: List of required column names
        logger: Optional logger for messages
    
    Returns:
        True if valid, False otherwise
    """
    if df is None or df.empty:
        if logger:
            logger.error("DataFrame is None or empty")
        return False
    
    missing_cols = set(required_columns) - set(df.columns)
    if missing_cols:
        if logger:
            logger.error(f"Missing required columns: {missing_cols}")
        return False
    
    if logger:
        logger.info(f"DataFrame validation passed. Shape: {df.shape}")
    
    return True


def check_missing_values(df: pd.DataFrame, 
                        columns: list,
                        logger: Optional[logging.Logger] = None) -> dict:
    """
    Check for missing values in specified columns.
    
    Args:
        df: DataFrame to check
        columns: Columns to check for missing values
        logger: Optional logger for messages
    
    Returns:
        Dictionary with column names and missing value counts
    """
    missing_data = {}
    
    for col in columns:
        if col in df.columns:
            missing_count = df[col].isna().sum()
            missing_pct = (missing_count / len(df)) * 100
            missing_data[col] = {
                'count': missing_count,
                'percentage': missing_pct
            }
            
            if logger and missing_count > 0:
                logger.warning(f"{col}: {missing_count} missing values ({missing_pct:.2f}%)")
    
    return missing_data


def load_pickle_safe(file_path: Path, 
                     logger: Optional[logging.Logger] = None) -> Optional[pd.DataFrame]:
    """
    Safely load a pickle file with error handling.
    
    Args:
        file_path: Path to pickle file
        logger: Optional logger for messages
    
    Returns:
        DataFrame if successful, None otherwise
    """
    try:
        if not file_path.exists():
            if logger:
                logger.error(f"File not found: {file_path}")
            return None
        
        df = pd.read_pickle(file_path)
        
        if logger:
            logger.info(f"Successfully loaded {file_path.name} - Shape: {df.shape}")
        
        return df
    
    except Exception as e:
        if logger:
            logger.error(f"Error loading {file_path}: {str(e)}")
        return None


def save_pickle_safe(df: pd.DataFrame, 
                     file_path: Path,
                     logger: Optional[logging.Logger] = None) -> bool:
    """
    Safely save a DataFrame to pickle with error handling.
    
    Args:
        df: DataFrame to save
        file_path: Path where to save the file
        logger: Optional logger for messages
    
    Returns:
        True if successful, False otherwise
    """
    try:
        # Ensure directory exists
        ensure_dir(file_path.parent)
        
        # Save the file
        df.to_pickle(file_path)
        
        if logger:
            logger.info(f"Successfully saved to {file_path}")
        
        return True
    
    except Exception as e:
        if logger:
            logger.error(f"Error saving to {file_path}: {str(e)}")
        return False


def get_data_summary(df: pd.DataFrame, 
                     logger: Optional[logging.Logger] = None) -> dict:
    """
    Get a summary of the DataFrame.
    
    Args:
        df: DataFrame to summarize
        logger: Optional logger for messages
    
    Returns:
        Dictionary with summary statistics
    """
    summary = {
        'shape': df.shape,
        'columns': list(df.columns),
        'dtypes': df.dtypes.to_dict(),
        'memory_usage_mb': df.memory_usage(deep=True).sum() / 1024**2,
        'missing_values': df.isna().sum().to_dict()
    }
    
    if logger:
        logger.info(f"Data Summary: {df.shape[0]} rows, {df.shape[1]} columns")
        logger.info(f"Memory usage: {summary['memory_usage_mb']:.2f} MB")
    
    return summary


class ProgressTracker:
    """Simple progress tracker for iterative operations."""
    
    def __init__(self, total: int, logger: Optional[logging.Logger] = None):
        self.total = total
        self.current = 0
        self.logger = logger
    
    def update(self, message: str = ""):
        """Update progress."""
        self.current += 1
        pct = (self.current / self.total) * 100
        
        if self.logger:
            self.logger.info(f"Progress: {self.current}/{self.total} ({pct:.1f}%) {message}")
    
    def reset(self):
        """Reset counter."""
        self.current = 0
