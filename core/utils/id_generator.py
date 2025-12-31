import random
import string
from datetime import datetime


def generate_model_object_id() -> str:
    """
    Generate a unique, human-readable model object ID
    
    Returns:
        str: Model object ID in format YYYYMMDD_HHMMSS_XXXX
        
    Example:
        >>> generate_model_object_id()
        '20250918_143205_A9F3'
    """
    # Get current timestamp
    now = datetime.now()
    
    # Format date and time: YYYYMMDD_HHMMSS
    timestamp = now.strftime("%Y%m%d_%H%M%S")
    
    # Generate 4-character random alphanumeric code (uppercase letters and digits)
    characters = string.ascii_uppercase + string.digits
    unique_code = ''.join(random.choices(characters, k=4))
    
    # Combine timestamp and unique code
    model_object_id = f"{timestamp}_{unique_code}"
    
    return model_object_id


def parse_model_object_id(model_object_id: str) -> dict:
    """
    Parse a model object ID to extract timestamp and unique code
    
    Args:
        model_object_id: Model object ID string
        
    Returns:
        dict: Parsed components (date, time, unique_code)
        
    Example:
        >>> parse_model_object_id('20250918_143205_A9F3')
        {'date': '20250918', 'time': '143205', 'unique_code': 'A9F3'}
    """
    try:
        parts = model_object_id.split('_')
        if len(parts) == 3:
            return {
                'date': parts[0],
                'time': parts[1],
                'unique_code': parts[2],
                'timestamp': f"{parts[0]}_{parts[1]}"
            }
        return None
    except Exception:
        return None
