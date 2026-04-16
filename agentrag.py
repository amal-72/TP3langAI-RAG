from langchain.agents import create_agent
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from dotenv import load_dotenv
from langchain_community.vectorstores import Chroma
from langchain.tools import tool
from langchain.messages import HumanMessage
from langchain_openai.embeddings import OpenAIEmbeddings
from langchain_core.tools import create_retriever_tool

load_dotenv(override=True)

chunks = [
    "je mappelle john et je travaille avec un salaire de 12000 euros",
    "j'ai 15 ans d'expérience dans la société",  
    "je suis d'origine française et j'habite à paris",
    "j'ai terminé mes études à l'université de paris en 2005",
]

embedding_model = OpenAIEmbeddings()

vectorstore = Chroma.from_texts(
    texts=chunks,
    collection_name="cv_tformation",
    embedding=embedding_model
      )

retriever = vectorstore.as_retriever()
retriever_tool = create_retriever_tool(
    retriever=retriever,
    name="cv_tool",
    description="Get information about an john",

)

@tool
def get_employee_info(name: str):
    """
    Get information about an employee given their (name , salary ,seniority)
    """
    print(f"Getting information for employee tool invoked")

    return {"name":name,"salary":12000,"seniority":"15"}

@tool
def send_mail(email:str , subject:str, content:str):
    """
    Send an email to a given email address with a subject and content
    """
    print(f"Email sent to {email} with subject {subject} and content {content}")
    return f"Email successfully sent to {email} with subject {subject} and content {content}"

llm = ChatOpenAI(model="gpt-4o", temperature=0)

agent = create_agent(
    model=llm, 
    tools=[get_employee_info, send_mail,retriever_tool],
    system_prompt="Answer to user query unsing provided tools and information about employees in the company "
    )



#resp = agent.invoke(input={"message": [HumanMessage(content="What is the salary of john?")]})
#print(resp['messages'][-1].content)