
from src.fraud_tools import FRAUD_TOOLS

for fraud_tool in FRAUD_TOOLS:
    print("\n" + "=" * 50)
    print("TOOL:", fraud_tool.name)
    print("=" * 50)

    result = fraud_tool.invoke({})
    print(result)
