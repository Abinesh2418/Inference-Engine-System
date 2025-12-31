"""
Test Model Registration Functionality

Tests the dynamic model registration API endpoints.
"""

import requests
import json
import time

BASE_URL = "http://localhost:8000"


def test_register_model():
    """Test registering a new model."""
    
    print("\n" + "="*80)
    print("TEST: Model Registration")
    print("="*80)
    
    # Test model data - Using unique model ID with timestamp
    from datetime import datetime, timedelta
    import random
    
    # Generate unique ID
    unique_id = random.randint(1000, 9999)
    
    model_data = {
        "model_name": f"Custom GPT Neo {unique_id}",
        "model_endpoint": f"https://api.custom.com/v1/models/gpt-neo-{unique_id}"
        # All other fields are optional with defaults
    }
    
    print(f"\n📝 Registering model: {model_data['model_name']}")
    print(f"   Endpoint: {model_data['model_endpoint']}")
    
    try:
        response = requests.post(
            f"{BASE_URL}/models/register",
            json=model_data,
            headers={"Content-Type": "application/json"}
        )
        
        print(f"\n📊 Response Status: {response.status_code}")
        
        if response.status_code == 201:
            result = response.json()
            print(f"✅ Success: {result.get('message')}")
            
            if result.get('model'):
                model = result['model']
                print(f"\n   Model ID: {model.get('model_id')}")
                print(f"   Name: {model.get('model_name')}")
                print(f"   Endpoint: {model.get('model_endpoint')}")
                print(f"   Rate Limit: {model.get('rate_limit_info')}")
                print(f"   Status: {'Active' if model.get('is_active') else 'Inactive'}")
            
            if result.get('embedding_shape'):
                print(f"   Embedding Shape: {result['embedding_shape']}")
            
            if model.get('created_at'):
                print(f"   Created At: {model.get('created_at')}")
            
            return result
        else:
            print(f"❌ Failed: {response.text}")
            return None
            
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        return None


def test_list_models():
    """Test listing all registered models."""
    
    print("\n" + "="*80)
    print("TEST: List All Models")
    print("="*80)
    
    try:
        response = requests.get(f"{BASE_URL}/models/list")
        
        print(f"\n📊 Response Status: {response.status_code}")
        
        if response.status_code == 200:
            result = response.json()
            models = result.get('models', [])
            
            print(f"✅ Found {len(models)} models:")
            
            for model in models:
                print(f"\n   • {model.get('model_name')} ({model.get('model_id')})")
                print(f"     Endpoint: {model.get('model_endpoint')}")
                print(f"     Rate Limit: {model.get('rate_limit_info')}")
                print(f"     Active: {model.get('is_active')}")
                if model.get('created_at'):
                    print(f"     Created: {model.get('created_at')}")
            
            return models
        else:
            print(f"❌ Failed: {response.text}")
            return None
            
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        return None


def test_get_model_details(model_id: str):
    """Test getting details for a specific model."""
    
    print("\n" + "="*80)
    print(f"TEST: Get Model Details - {model_id}")
    print("="*80)
    
    try:
        response = requests.get(f"{BASE_URL}/models/{model_id}")
        
        print(f"\n📊 Response Status: {response.status_code}")
        
        if response.status_code == 200:
            result = response.json()
            model = result.get('model')
            
            if model:
                print(f"✅ Model Details:")
                print(json.dumps(model, indent=2))
            else:
                print("❌ No model data in response")
            
            return model
        else:
            print(f"❌ Failed: {response.text}")
            return None
            
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        return None


def test_deactivate_model(model_id: str):
    """Test deactivating a model (soft delete)."""
    
    print("\n" + "="*80)
    print(f"TEST: Deactivate Model - {model_id}")
    print("="*80)
    
    try:
        response = requests.post(f"{BASE_URL}/models/{model_id}/deactivate")
        
        print(f"\n📊 Response Status: {response.status_code}")
        
        if response.status_code == 200:
            result = response.json()
            print(f"✅ {result.get('message')}")
            return True
        else:
            print(f"❌ Failed: {response.text}")
            return False
            
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        return False


def test_delete_model(model_id: str):
    """Test permanently deleting a model."""
    
    print("\n" + "="*80)
    print(f"TEST: Delete Model - {model_id}")
    print("="*80)
    
    try:
        response = requests.delete(f"{BASE_URL}/models/{model_id}")
        
        print(f"\n📊 Response Status: {response.status_code}")
        
        if response.status_code == 200:
            result = response.json()
            print(f"✅ {result.get('message')}")
            return True
        else:
            print(f"❌ Failed: {response.text}")
            return False
            
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        return False


def test_register_invalid_model():
    """Test registering a model with invalid data."""
    
    print("\n" + "="*80)
    print("TEST: Invalid Model Registration")
    print("="*80)
    
    # Missing model_endpoint (required field)
    invalid_data = {
        "model_name": "Invalid Model"
        # Missing model_endpoint - this should fail
    }
    
    print(f"\n📝 Attempting to register invalid model...")
    
    try:
        response = requests.post(
            f"{BASE_URL}/models/register",
            json=invalid_data,
            headers={"Content-Type": "application/json"}
        )
        
        print(f"\n📊 Response Status: {response.status_code}")
        
        if response.status_code == 422:
            print(f"✅ Correctly rejected invalid data")
            print(f"   Error: {response.json()}")
            return True
        else:
            print(f"❌ Unexpected response: {response.text}")
            return False
            
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        return False


def run_all_tests():
    """Run all model registration tests."""
    
    print("\n" + "="*80)
    print("MODEL REGISTRATION TEST SUITE")
    print("="*80)
    print("\nMake sure the server is running on http://localhost:8000")
    print("Start with: python main.py")
    print("="*80)
    
    time.sleep(1)
    
    # Test 1: List existing models
    test_list_models()
    time.sleep(1)
    
    # Test 2: Register a new model
    result = test_register_model()
    time.sleep(1)
    
    # Test 3: List models again (should show new model)
    models = test_list_models()
    time.sleep(1)
    
    # Test 4: Get details of newly registered model
    if result and result.get('model'):
        model_id = result['model'].get('model_id')
        if model_id:
            test_get_model_details(model_id)
            time.sleep(1)
            
            # Test 5: Deactivate the model
            # Uncomment to test deactivation:
            # test_deactivate_model(model_id)
            # time.sleep(1)
            
            # Test 6: Delete the model
            # Uncomment to test deletion:
            # test_delete_model(model_id)
            # time.sleep(1)
    
    # Test 7: Invalid registration
    test_register_invalid_model()
    
    print("\n" + "="*80)
    print("✅ Test Suite Complete")
    print("="*80)


if __name__ == "__main__":
    run_all_tests()
