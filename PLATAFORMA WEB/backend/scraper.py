# backend/scraper.py
import re
import time
import pandas as pd
from datetime import datetime, timedelta
from bs4 import BeautifulSoup
from selenium import webdriver
from dateutil.relativedelta import relativedelta
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC

def _convertir_fecha(fecha_texto):
    """Convierte fechas relativas a formato mm/yy."""
    hoy = datetime.today()
    texto_a_numeral = {"un": 1, "una": 1}
    match = re.search(r"(?:Hace|)(?:\s+|)(un|una|\d+)\s+(día|semana|mes|año)s?\s*(atrás)?", fecha_texto, re.IGNORECASE)
    
    if match:
        cantidad_texto = match.group(1).lower()
        unidad = match.group(2).lower()
        cantidad = texto_a_numeral.get(cantidad_texto, int(cantidad_texto) if cantidad_texto.isdigit() else 1)
        
        if "día" in unidad:
            fecha_final = hoy - timedelta(days=cantidad)
        elif "semana" in unidad:
            fecha_final = hoy - timedelta(weeks=cantidad)
        elif "mes" in unidad:
            fecha_final = hoy - relativedelta(months=cantidad)
        elif "año" in unidad:
            fecha_final = hoy - relativedelta(years=cantidad)
        
        return fecha_final.strftime("%m/%y")
    return fecha_texto

def get_google_maps_reviews(place_url):
    """
    Realiza web scraping en una URL de Google Maps y devuelve un DataFrame con las reseñas.
    """
    # Configurar ChromeDriver desde variable de entorno si existe
    import os
    driver_path = os.getenv("CHROMEDRIVER_PATH", None)
    service = Service(executable_path=driver_path) if driver_path else Service()
    options = webdriver.ChromeOptions()
    # Agregar opción para ejecutar sin interfaz gráfica (modo headless)
    options.add_argument('--headless=new')
    options.add_argument('--disable-gpu')
    options.add_argument('--no-sandbox')
    options.add_argument('--window-size=1280,1024')
    options.add_argument('--lang=es-ES')
    options.add_argument('--user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36')
    driver = webdriver.Chrome(service=service, options=options)
    driver.get(place_url)
    reviews_data = []

    try:
        # 1. Gestionar posibles banners de consentimiento de cookies
        try:
            for c_xpath in ["//button[contains(., 'Aceptar')]", "//button[contains(., 'Accept')]"]:
                c_btns = driver.find_elements(By.XPATH, c_xpath)
                if c_btns:
                    driver.execute_script("arguments[0].click();", c_btns[0])
                    time.sleep(1)
                    break
        except Exception:
            pass

        # 2. Obtener nombre del establecimiento
        place_name_text = "Aseguradora Analizada"
        try:
            WebDriverWait(driver, 12).until(EC.presence_of_element_located((By.CLASS_NAME, "DUwDvf")))
            place_name_element = driver.find_element(By.CLASS_NAME, "DUwDvf")
            place_name_text = place_name_element.text.strip()
        except Exception:
            try:
                place_name_text = driver.title.split("-")[0].strip()
            except Exception:
                pass

        # 3. Hacer clic en la pestana de resenas
        tab_clicked = False
        review_selectors = [
            "//button[contains(@aria-label, 'Rese') or contains(., 'Rese')]",
            "//div[contains(text(), 'Rese')]",
            "//button[contains(@class, 'hh2c6')]",
            "//button[@role='tab'][2]"
        ]
        for sel in review_selectors:
            try:
                btn = WebDriverWait(driver, 5).until(EC.element_to_be_clickable((By.XPATH, sel)))
                driver.execute_script("arguments[0].click();", btn)
                tab_clicked = True
                break
            except Exception:
                continue
        
        time.sleep(2.5)

        # 4. Localizar contenedor scrolleable
        scrollable_div = None
        for s_sel in [
            "div.m6QErb.DxyBCb.kA9KIf.dS8AEf.XiKgde",
            "div.m6QErb.DxyBCb",
            "div.m6QErb[aria-label]"
        ]:
            cands = driver.find_elements(By.CSS_SELECTOR, s_sel)
            for c in cands:
                if c.find_elements(By.CLASS_NAME, "jftiEf"):
                    scrollable_div = c
                    break
            if scrollable_div:
                break

        if not scrollable_div:
            cands = driver.find_elements(By.CSS_SELECTOR, "div.m6QErb.DxyBCb")
            if cands:
                scrollable_div = cands[-1]

        # 5. Scroll progresivo
        last_review_count = 0
        scroll_attempts = 0
        max_attempts = 6
        while scroll_attempts < max_attempts:
            if scrollable_div:
                driver.execute_script("arguments[0].scrollTop = arguments[0].scrollHeight", scrollable_div)
            time.sleep(2)
            soup = BeautifulSoup(driver.page_source, "html.parser")
            reviews_elements = soup.find_all("div", class_="jftiEf")
            current_review_count = len(reviews_elements)
            if current_review_count == last_review_count:
                scroll_attempts += 1
            else:
                last_review_count = current_review_count
                scroll_attempts = 0
            if current_review_count >= 35:
                break

        # 6. Expandir textos truncados
        more_buttons = driver.find_elements(By.CLASS_NAME, "w8nwRe")
        for button in more_buttons:
            try:
                driver.execute_script("arguments[0].click();", button)
            except Exception:
                pass

        soup = BeautifulSoup(driver.page_source, "html.parser")
        reviews_elements = soup.find_all("div", class_="jftiEf")

        for review_element in reviews_elements:
            try:
                review_text_element = review_element.find("span", class_="wiI7pd")
                review_text = review_text_element.text.strip() if review_text_element else ""
                
                raw_rating = review_element.find("span", class_="kvMYJc")
                rating = 4.0
                if raw_rating and "aria-label" in raw_rating.attrs:
                    m = re.search(r"(\d+)", raw_rating["aria-label"])
                    if m:
                        rating = float(m.group(1))

                review_date_element = review_element.find("span", class_="rsqaWe")
                review_date = _convertir_fecha(review_date_element.text.strip()) if review_date_element else "Reciente"
                
                # Solo procesar opiniones que contengan texto utilizable para los modelos
                if review_text:
                    reviews_data.append({
                        "name": place_name_text,
                        "review": review_text,
                        "estrellas": rating,
                        "review_date": review_date
                    })
            except Exception as e:
                print(f"[WARN] Error procesando una resena: {e}")
    except Exception as e:
        print(f"[ERROR] Error general en el scraper: {e}")
    finally:
        driver.quit()

    return pd.DataFrame(reviews_data)