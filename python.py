from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.runnables import RunnableParallel, RunnablePassthrough
import asyncio
from pydantic import BaseModel,Field
import os

api_key = os.environ.get("GEMENI") 
llm = ChatGoogleGenerativeAI(
    api_key=api_key,
    model="gemini-2.5-flash",  
    temperature=0,
)

class Sentiment(BaseModel):
    sentiment: str = Field(
        description="The overall sentiment of the text. Must be 'positive', 'negative', or 'neutral'."
    )
    score: int = Field(
        description="A sentiment score from 1 (extremely negative) to 10 (extremely positive)."
    )
    keyPhrases:str=Field(description="determines the key phrases")

class Feature(BaseModel):
    feature:list[str]=Field(description="extract features explained like battery, sound, comfort, price, connectivity etc")
# parsers
feature_parser=JsonOutputParser(pydantic_object=Feature)
sentiment_parser=JsonOutputParser(pydantic_object=Sentiment)
# instructions
feature_formatInstructions=feature_parser.get_format_instructions()
Sentiment_formatInstructions=sentiment_parser.get_format_instructions()
# Sample review
review= """
I bought this wireless headphones last week. The battery life is amazing - lasts 20 hours!
Sound quality is crystal clear with deep bass. However, the ear cushions are a bit tight 
for my ears and the Bluetooth pairing took several attempts. Overall, worth the $79 price tag.
"""
promptSentemiment=ChatPromptTemplate.from_messages([
    ("system","You are an expert review analyzer. Extract the sentiment details from the text.\n\n{Sentiment_formatInstructions}"),
    ( ("user", "Analyze this review:\n\n{review}"))
])
promptFeauture=ChatPromptTemplate.from_messages([
    ("system","You are an expert review analyzer.your role is to extract the features defined in the review.\n\n{feature_formatInstructions}"),
    ( ("user", "Analyze this review:\n\n{review}"))
])

chain1=promptFeauture | llm | feature_parser
chain2=promptSentemiment |llm | sentiment_parser
combinedChain=RunnableParallel(
    features=chain1,
    sentiment=chain2
)
results = combinedChain.invoke({
    "review": review,
    "feature_formatInstructions": feature_formatInstructions,
    "Sentiment_formatInstructions": Sentiment_formatInstructions  # <-- Change the "s" to capital "S"
})

print("--- Features Extracted ---")
print(results["features"])

print("\n--- Sentiment Analysis ---")
print(results["sentiment"])