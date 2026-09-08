import asyncio
import time
import pandas as pd
from twikit import Client
async def scrape_tweets(query, filename, max_tweets=150):
client = Client(language='es-ES')
try:
client.load_cookies("cookies.json")
print("Cookies cargadas correctamente.")
except Exception as e:
print(f"Error al cargar cookies: {e}. Iniciando sesion...")
await client.login(
auth_info_1="-",
auth_info_2="-",
password="-"
)
client.save_cookies("cookies.json")
print("Sesion iniciada y cookies guardadas.")
tweets_data = []
cursor = None
print(f"Buscando tweets sobre '{query}'...")

while len(tweets_data) < max_tweets:
try:
result = await client.search_tweet(query, cursor=cursor, product="Top")
for tweet in result:
tweets_data.append({
"usuario": tweet.user.screen_name,
"resena": tweet.full_text
})
cursor = result.next_cursor
print(f"Encontrados {len(tweets_data)} tweets. Esperando 3 segundos...")
await asyncio.sleep(3)
except Exception as e:
print(f"Error durante la busqueda: {e}")
break
df = pd.DataFrame(tweets_data)
df.to_excel(filename, index=False)
print(f"Se guardaron {len(tweets_data)} tweets en {filename}")
async def main():
await scrape_tweets("rimac seguros", "rimac_seguros_tweets.xlsx")
await scrape_tweets("interseguro", "interseguro_tweets.xlsx")
if __name__ == "__main__":
asyncio.run(main())
