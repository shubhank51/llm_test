from deepeval import assert_test
from deepeval.metrics import FaithfulnessMetric

def test_hallucination_with_gpt4():
    context = """
    
    """

    input_text = "Who founded Tesla and where is it headquartered?"
    
    # GPT-4 generated answer (example)
    actual_output = """
    Tesla was founded by Martin Eberhard and Marc Tarpenning.
    Its headquarters is in Austin, Texas.
    """

    # Create hallucination detection metric
    metric = FaithfulnessMetric(
        context=context,       # Ground truth context
        model="gpt-4o-mini",   # LLM used as judge (allowed + faster)
        threshold=0.7 # range          # Minimum score to pass
    )
  

    assert_test(
        input=input_text,
        actual_output=actual_output,
        metrics=[metric]
    )
