from typing import Any, Optional, Dict
from openai import AsyncOpenAI
from agents import (
    Agent,
    Runner,
    RunContextWrapper,
    OpenAIChatCompletionsModel,
    set_tracing_export_api_key,
    function_tool,  # <- tool decorator
)
from dotenv import load_dotenv, find_dotenv
from pydantic import BaseModel, Field
import os
import asyncio

# ---------- ENV LOAD ----------
load_dotenv(find_dotenv(), override=True)

api_key = os.getenv("OPENAI_API_KEY1")         # .env se API key
base_url = os.getenv("OPENAI_BASE_URL1")       # .env se base URL
model_name = os.getenv("OPENAI_MODEL_NAME1")   # .env se model name

client = AsyncOpenAI(api_key=api_key, base_url=base_url)              # OpenAI async client
model = OpenAIChatCompletionsModel(openai_client=client, model=model_name)  # Agent SDK model wrapper
set_tracing_export_api_key(api_key=api_key)    # tracing (optional)

# ---------- IN-MEMORY HOTEL "DB" ----------
# Yahan multiple hotels ka demo data
hotels: Dict[str, Dict[str, str]] = {
    "Pearl Continental": {
        "location": "Karachi",
        "price": "15000 PKR per night",
        "rooms": "Deluxe, Executive, Suite",
    },
    "Serena Hotel": {
        "location": "Islamabad",
        "price": "20000 PKR per night",
        "rooms": "Standard, Business, Presidential Suite",
    },
    "Avari Towers": {
        "location": "Lahore",
        "price": "12000 PKR per night",
        "rooms": "Single, Double, Family Suite",
    },
}

# Last selected hotel ko context ke tor par rakhne ke liye
last_selected_hotel: Optional[str] = None


# ---------- TOOL: Add/Update Hotel ----------
class UpsertHotelArgs(BaseModel):
    name: str = Field(..., description="Hotel name")
    location: str = Field(..., description="City/Location of the hotel")
    price: str = Field(..., description="Price string, e.g., '18000 PKR per night'")
    rooms: str = Field(..., description="Comma-separated room types")

@function_tool
def upsert_hotel(args: UpsertHotelArgs) -> str:
    """
    Roman Urdu: Ye tool naya hotel add karta ya existing ko update karta hai.
    """
    hotels[args.name] = {
        "location": args.location,
        "price": args.price,
        "rooms": args.rooms,
    }
    return f"Hotel '{args.name}' saved/updated. Location={args.location}, Price={args.price}, Rooms={args.rooms}"


# ---------- Helper: Hotel detection ----------
def normalize(text: str) -> str:
    # Roman Urdu: simple lower-case comparison ke liye normalize
    return "".join(ch.lower() for ch in text)

def detect_hotel(query: str) -> Optional[str]:
    """
    Roman Urdu: User query me se hotel ka naam dhoondta hai (simple substring match).
    Agar exact naam na ho to partial token match bhi try karta.
    """
    q = normalize(query)
    # direct substring
    for name in hotels.keys():
        if normalize(name) in q:
            return name
    # partial token match (agar user ne "Avari Karachi" likha)
    tokens = [t for t in q.replace(",", " ").split() if t]
    for name in hotels.keys():
        name_tokens = normalize(name).split()
        overlap = len(set(tokens) & set(name_tokens))
        if overlap >= max(1, len(name_tokens) - 1):
            return name
    return None


# ---------- Dynamic Instructions ----------
def get_dynamic_instructions(user_query: str, current_hotel: Optional[str]) -> str:
    """
    Roman Urdu: Yahan per-agent instructions har query pe dynamic banti hain.
    Agar hotel mil jaye to uska context inject hota; warna available hotels list kar ke
    user se poochta hai kaunsa hotel chahiye.
    """
    known_list = ", ".join(hotels.keys())

    # 1) Try detect from current query
    detected = detect_hotel(user_query)

    # 2) Pronoun-based follow-up: "there", "that hotel", "it"
    followup_pronouns = ("there", "that hotel", "that one", "it", "the hotel")
    if not detected and current_hotel and any(p in user_query.lower() for p in followup_pronouns):
        detected = current_hotel

    if detected:
        h = hotels[detected]
        return (
            f"You are a hotel booking and information agent.\n"
            f"FOCUS HOTEL: {detected}\n"
            f"Hotel Data:\n"
            f"- Location: {h['location']}\n"
            f"- Price: {h['price']}\n"
            f"- Rooms: {h['rooms']}\n\n"
            f"Rules:\n"
            f"- Answer ONLY using the FOCUS HOTEL details above.\n"
            f"- If user asks to modify/add hotel info, call the `upsert_hotel` tool.\n"
            f"- If user asks about another hotel, ask which one (Available: {known_list}).\n"
        )
    else:
        return (
            "You are a hotel booking and information agent.\n"
            "No specific hotel identified from the query.\n"
            f"Ask the user which hotel they mean. Available hotels: {known_list}.\n"
            "If the user provides details to add/update a hotel, call the `upsert_hotel` tool.\n"
        )


# ---------- MAIN LOOP ----------
async def main():
    global last_selected_hotel

    print("Hotel Agent ready! Type 'exit' to quit.")
    while True:
        user_query = input("\nYou: ")
        if user_query.strip().lower() == "exit":
            break

        # Dynamic instructions banayein (context = last_selected_hotel)
        dynamic_instructions = get_dynamic_instructions(user_query, last_selected_hotel)

        # Agent banayein har turn per fresh dynamic instructions ke sath
        hotel_agent = Agent(
            "HotelAgent",
            instructions=dynamic_instructions,  # <- dynamic!
            model=model,
            tools=[upsert_hotel],               # <- tool attach
        )

        # Run agent on the user query
        result = await Runner.run(hotel_agent, user_query)

        # Output dikhayein
        print(f"\n🤖 Agent: {result.final_output}")

        # Context update: agar is query se koi hotel detect hua to usko remember kar lo
        detected_now = detect_hotel(user_query)
        if detected_now:
            last_selected_hotel = detected_now

        # Bonus: agar agent ne tool call kiya ho aur user ne naya hotel add kiya,
        # to user immediately verify kar sakta hai by asking "list hotels"
        if user_query.strip().lower() in ("list hotels", "show hotels", "hotels?"):
            print("Known hotels:", ", ".join(hotels.keys()))

# Run the async loop
if __name__ == "__main__":
    asyncio.run(main())
