import os
import yfinance as yf
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from pydantic import BaseModel, Field

# 1. Load environment
load_dotenv()

# 2. Define the schema for structured output
class StockAnalysis(BaseModel):
    company_name: str = Field(description="Full name of the company")
    ticker: str = Field(description="Stock symbol")
    current_price: float = Field(description="Current price in USD")
    analysis_summary: str = Field(description="Brief 2-sentence market analysis")
    market_sentiment: str = Field(description="BULLISH, BEARISH, or NEUTRAL")
    recommendation: str = Field(description="BUY, SELL, or HOLD")

def run_analysis(symbol: str):
    try:
        # 3. Data Retrieval
        stock = yf.Ticker(symbol)
        info = stock.info
        price = info.get('regularMarketPrice') or info.get('currentPrice')
        name = info.get('longName', symbol)

        if not price:
            return {"error": f"Data for {symbol} not found."}

        # 4. LLM Configuration (Using stable 8b-instant model)
        llm = ChatGroq(
            model="llama-3.1-8b-instant", 
            api_key=os.getenv("GROQ_API_KEY"),
            temperature=0
        )
        
        parser = JsonOutputParser(pydantic_object=StockAnalysis)

        # 5. Professional Prompt
        prompt = ChatPromptTemplate.from_template(
            "You are a senior financial analyst. Analyze the following data:\n"
            "Company: {name}\n"
            "Ticker: {ticker}\n"
            "Current Price: {price} USD\n\n"
            "{format_instructions}"
        )
        
        prompt = prompt.partial(format_instructions=parser.get_format_instructions())

        # 6. Build and Invoke Chain
        chain = prompt | llm | parser
        
        return chain.invoke({
            "name": name,
            "ticker": symbol,
            "price": price
        })

    except Exception as e:
        return {"error": str(e)}

if __name__ == "__main__":
    ticker_input = "NVDA"
    print(f"--- ANALYZING {ticker_input} ---")
    
    result = run_analysis(ticker_input)
    
    if "error" not in result:
        # Output is now a clean Python dictionary
        print(f"Company: {result['company_name']}")
        print(f"Price:   {result['current_price']} USD")
        print(f"Verdict: {result['recommendation']} ({result['market_sentiment']})")
        print(f"Note:    {result['analysis_summary']}")
    else:
        print(f"Error: {result['error']}")