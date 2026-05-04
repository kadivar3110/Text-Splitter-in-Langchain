from langchain.text_splitter import RecursiveCharacterTextSplitter

text = """
In statistics, linear regression is a model that estimates the relationship between a scalar response (dependent variable) and one or more explanatory variables (regressor or independent variable).

Linear regression is linear in its unknown parameters (i.e., the parameters appear only to the first power) not necessarily in variables.

From a mathematical perspective, X and Y are treated as variables, and the parameters are considered fixed constants but from a statistics perspective, the focus is on the parameters. Once we substitute observed data for X and Y, the model becomes a function of the parameters, which then behave like variables that need to be estimated.
"""

splitter = RecursiveCharacterTextSplitter(
    chunk_size = 200,
    chunk_overlap = 0,
    separators = ["\n\n", "\n", " ", ""]
)

result = splitter.split_text(text)
print(result)
for i in range(len(result)):
    print(result[i])
    print(len(result[i]))