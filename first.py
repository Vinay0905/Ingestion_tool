# main.ipynb

# 1. Install necessary libraries
# You can run this cell once to install everything.
# !pip install langchain langgraph langchain-community langchain-openai python-dotenv pandas Office365-REST-Python-Client

# 2. Import Libraries
import os
from dotenv import load_dotenv
import pandas as pd
from typing import TypedDict, Annotated, Sequence
import operator
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, END

# 3. Load Environment Variables
# Create a .env file in your project directory and add your OpenRouter API key:
# OPENROUTER_API_KEY="your_key_here"
load_dotenv()

# It's a good practice to check if the key is loaded
if "OPENROUTER_API_KEY" not in os.environ:
    print("OpenRouter API key not found. Please add it to your .env file.")

# 4. Set up the Language Model using OpenRouter
# We will use the ChatOpenAI class, but point it to the OpenRouter API.
# You can choose a free model from the OpenRouter documentation.
llm = ChatOpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.environ["OPENROUTER_API_KEY"],
    model="mistralai/mistral-7b-instruct:free", # Example of a free model
    temperature=0,
)

# 5. Define the State for our Graph
# The state will hold the data as it passes through the graph.
class AgentState(TypedDict):
    file_path: str
    raw_data: pd.DataFrame
    cleaned_data: pd.DataFrame
    exceptions: pd.DataFrame
    agent_outcome: str

# 6. Define the Nodes of our Graph (The Agent's Tools)

def ingest_data(state: AgentState):
    """
    Node to ingest data from a local file path.
    In a real-world scenario, this could be extended to fetch from FTP or SharePoint.
    """
    print("---INGESTING DATA---")
    file_path = state.get('file_path')
    try:
        # Handle different file types
        file_ext = file_path.split('.')[-1].lower()
        if file_ext == 'csv':
            raw_df = pd.read_csv(file_path)
        elif file_ext in ['xlsx', 'xls']:
            raw_df = pd.read_excel(file_path)
        elif file_ext == 'json':
            raw_df = pd.read_json(file_path)
        elif file_ext == 'parquet':
            raw_df = pd.read_parquet(file_path)
        else:
            raise ValueError(f"Unsupported file format: {file_ext}")
        return {"raw_data": raw_df}
    except Exception as e:
        print(f"Error ingesting data: {e}")
        return {"agent_outcome": f"Failed to ingest data: {e}"}


def clean_and_validate_data(state: AgentState):
    """
    Node to clean the data using the LLM.
    """
    print("---CLEANING & VALIDATING DATA---")
    raw_df = state.get('raw_data')
    if raw_df is None:
        return {"agent_outcome": "No raw data to process."}

    # This is a simplified example. You would create a more sophisticated prompt.
    prompt = f"""
    You are a data cleaning assistant. Please analyze the following input data and standardize it.
    - Remove any duplicate rows.
    - Ensure all column headers are in snake_case.
    - Identify rows with missing critical data (e.g., empty 'sale_amount').

    Here is the data:
    {raw_df.to_string()}

    Return ONLY the cleaned data as a CSV string, and a separate CSV string for the exceptions.
    Use '---' as a separator between the cleaned data and the exceptions.
    """

    response = llm.invoke([HumanMessage(content=prompt)])
    response_content = response.content

    try:
        cleaned_str, exceptions_str = response_content.split('---')
        from io import StringIO
        cleaned_df = pd.read_csv(StringIO(cleaned_str))
        exceptions_df = pd.read_csv(StringIO(exceptions_str))

        return {"cleaned_data": cleaned_df, "exceptions": exceptions_df}
    except Exception as e:
        print(f"Error processing LLM response: {e}")
        return {"agent_outcome": f"Failed to process LLM response: {e}"}


def save_results(state: AgentState):
    """
    Node to save the final, processed data.
    """
    print("---SAVING RESULTS---")
    cleaned_df = state.get('cleaned_data')
    exceptions_df = state.get('exceptions')

    if cleaned_df is not None:
        cleaned_df.to_csv("data/output/cleaned_data.csv", index=False)
        print("Cleaned data saved.")

    if exceptions_df is not None:
        exceptions_df.to_csv("data/exceptions/exceptions.csv", index=False)
        print("Exceptions saved.")

    return {"agent_outcome": "Processing complete."}


# 7. Define the Graph
workflow = StateGraph(AgentState)

# Add the nodes
workflow.add_node("ingest_data", ingest_data)
workflow.add_node("clean_and_validate_data", clean_and_validate_data)
workflow.add_node("save_results", save_results)

# Set the entry and end points
workflow.set_entry_point("ingest_data")
workflow.add_edge("ingest_data", "clean_and_validate_data")
workflow.add_edge("clean_and_validate_data", "save_results")
workflow.add_edge("save_results", END)

# Compile the graph into a runnable app
app = workflow.compile()


# 8. Run the Agent
# To run this, you'll first need to create a sample CSV file.
# For example, create a file named 'sample_data.csv' in the 'data/input/' directory.
#
# sample_data.csv:
# Sale ID,Customer Name,Sale Amount
# 1,John Doe,100
# 2,Jane Smith,
# 3,John Doe,100
# 4,Peter Jones,250

# The input to the app is a dictionary with the initial state.
inputs = {"file_path": "data/input/sample_data.csv"}
result = app.invoke(inputs)

print("\n---FINAL OUTCOME---")
print(result.get('agent_outcome'))
