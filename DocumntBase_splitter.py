from langchain.text_splitter import RecursiveCharacterTextSplitter, Language

text = """
def total_calc(bill_amount, tip_perc=10):
    Calculate total amount including tip
    total = bill_amount * (1 + 0.01 * tip_perc)
    return round(total, 2)

# Generate synthetic data
np.random.seed(42)
X = 2 * np.random.rand(100, 1)
y = 4 + 3 * X + np.random.randn(100, 1)

# Create and train the model
model = LinearRegression()
model.fit(X, y)

print("Intercept:", model.intercept_[0])
print("Coefficient:", model.coef_[0][0])

"""

splitter = RecursiveCharacterTextSplitter.from_language(
    language = Language.PYTHON, ## Markdown , Latex, Code, json 
    chunk_size = 158,
    chunk_overlap = 0

)
result = splitter.split_text(text)

print(len(result[0]))
print(result[0])
print("\n")
print(len(result[1]))
print(result[1])

print(result)