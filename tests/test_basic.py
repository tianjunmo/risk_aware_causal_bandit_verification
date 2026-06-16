from src.data_generator import generate

def test():
    df = generate(100)
    assert len(df) == 100