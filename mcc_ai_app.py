import os
import time
import logging
import requests
import json
import threading
import queue
import asyncio
import socket
from datetime import datetime, timezone
from bs4 import BeautifulSoup
from fastapi import FastAPI, Request, Depends, HTTPException, status
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
from pydantic import BaseModel, HttpUrl, field_validator
import ipaddress
from urllib.parse import urlparse
from crewai import Agent, Task, Crew, Process
from langchain.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from google.ads.googleads.client import GoogleAdsClient
from google.ads.googleads.errors import GoogleAdsException

# --- SEGURIDAD Y RESILIENCIA ---
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded
from logging.handlers import RotatingFileHandler
from tenacity import retry, stop_after_attempt, wait_exponential

load_dotenv()

# ==========================================
# 0. CONFIGURACIÓN DE RUTAS Y LOGS
# ==========================================
LOGS_BASE_DIR = os.path.abspath("logs/executions")
CLIENTS_FALLBACK_PATH = "clients.json"

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        RotatingFileHandler("mcc_agency.log", maxBytes=5_000_000, backupCount=3, encoding='utf-8')
    ]
)
logger = logging.getLogger("MCC_Agency")

# ==========================================
# 1. SEGURIDAD: TOKENS POR ROL (RBAC)
# ==========================================
VALID_TOKENS = {
    os.getenv("TOKEN_ADMIN"): "admin",
    os.getenv("TOKEN_VIEWER"): "viewer"
}
# Limpiar nulos del diccionario
VALID_TOKENS = {k: v for k, v in VALID_TOKENS.items() if k}

if not VALID_TOKENS:
    # Fallback solo para entornos locales de pruebas, en prod debería fallar
    logger.warning("No se encontraron tokens en .env, usando token por defecto para desarrollo.")
    VALID_TOKENS["super_secreto_123"] = "admin"

security = HTTPBearer()

def get_current_user_role(credentials: HTTPAuthorizationCredentials = Depends(security)) -> str:
    """Valida el token proporcionado en la cabecera Bearer y devuelve el rol."""
    token = credentials.credentials
    role = VALID_TOKENS.get(token)
    if not role:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token de acceso inválido o expirado.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return role

def require_admin(role: str = Depends(get_current_user_role)):
    """Dependencia para restringir endpoints de mutación o escritura a administradores."""
    if role != "admin":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Operación no permitida. Se requieren privilegios de administrador."
        )
    return role

# ==========================================
# 2. CONFIGURACIÓN DE GOOGLE ADS API
# ==========================================
SIMULATION_MODE = os.getenv("SIMULATION_MODE", "True").lower() == "true"

if SIMULATION_MODE:
    logger.warning("MODO SIMULACIÓN ACTIVADO. Las llamadas a APIs externas de Ads/Noticias serán mockeadas.")
else:
    logger.info("MODO PRODUCCIÓN ACTIVADO. Extrayendo datos reales de Google Ads API.")

mcc_id_raw = os.getenv("GOOGLE_ADS_MCC_ID", "")
mcc_id_clean = mcc_id_raw.replace("-", "").replace(" ", "")

GOOGLE_ADS_CREDENTIALS = {
    "developer_token": os.getenv("GOOGLE_ADS_DEVELOPER_TOKEN", ""),
    "client_id": os.getenv("GOOGLE_ADS_CLIENT_ID", ""),
    "client_secret": os.getenv("GOOGLE_ADS_CLIENT_SECRET", ""),
    "refresh_token": os.getenv("GOOGLE_ADS_REFRESH_TOKEN", ""),
    "use_proto_plus": True 
}

if mcc_id_clean:
    GOOGLE_ADS_CREDENTIALS["login_customer_id"] = mcc_id_clean

try:
    if GOOGLE_ADS_CREDENTIALS.get("developer_token") and GOOGLE_ADS_CREDENTIALS.get("login_customer_id"):
        google_ads_client = GoogleAdsClient.load_from_dict(GOOGLE_ADS_CREDENTIALS)
        logger.info("✅ API de Google Ads conectada exitosamente.")
    else:
        google_ads_client = None
        logger.warning("⚠️ Faltan credenciales clave. Usando modo simulación para DB.")
except Exception as e:
    logger.error(f"❌ Error al conectar API de Google Ads: {e}")
    google_ads_client = None

# ==========================================
# 3. UTILIDADES DE SEGURIDAD (SSRF & FS)
# ==========================================

def get_safe_client_dir(client_id: str) -> str:
    """Sanea el ID de cliente y construye una ruta segura para prevenir Path Traversal."""
    safe_id = os.path.basename(client_id) 
    log_dir = os.path.join(LOGS_BASE_DIR, safe_id)
    
    if not os.path.abspath(log_dir).startswith(LOGS_BASE_DIR):
        raise HTTPException(status_code=400, detail="ID de cliente con formato no permitido.")
    return log_dir

def validate_public_url(url_val) -> str:
    """Valida una URL para prevenir SSRF, incluyendo resolución DNS con timeout."""
    url_str = str(url_val)
    parsed = urlparse(url_str)
    hostname = parsed.hostname
    
    if not hostname: 
        raise ValueError("URL inválida.")
    
    if hostname.lower() in ['localhost', '127.0.0.1', '::1', 'testserver', '0.0.0.0']: 
        raise ValueError("URLs locales no permitidas.")
    
    try:
        # Resolución DNS con timeout para evitar cuelgues por DNS lents
        socket.setdefaulttimeout(3.0)
        resolved_ip = socket.gethostbyname(hostname)
        ip = ipaddress.ip_address(resolved_ip)
        
        if ip.is_private or ip.is_loopback or ip.is_link_local:
            raise ValueError(f"El dominio '{hostname}' resuelve a una IP privada ({resolved_ip}) no permitida.")
            
    except socket.timeout:
        raise ValueError("Error DNS: Tiempo de espera agotado al verificar el dominio.")
    except socket.gaierror:
        raise ValueError(f"Error DNS: No se pudo resolver el hostname: {hostname}")
    except Exception as e:
        if "IP privada" in str(e): raise
        raise ValueError(f"Validación de URL fallida: {e}")
        
    return url_str

# ==========================================
# 4. HERRAMIENTAS DE LOS AGENTES (CONEXIÓN REAL/MOCK)
# ==========================================

def _make_llm():
    return ChatGoogleGenerativeAI(
        model="gemini-2.5-flash-preview-09-2025",
        verbose=True,
        temperature=0.3
    )

@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
def _call_google_ads_search(ga_service, cid: str, query: str):
    """Ejecuta una búsqueda GAQL con reintentos automáticos."""
    return ga_service.search(customer_id=cid, query=query)

@tool("Leer sitio web del cliente")
def scrape_client_website(url: str) -> str:
    """Extrae el texto de la web del cliente para entender su tono, servicios y precios."""
    try:
        session = requests.Session()
        session.max_redirects = 3
        headers = {'User-Agent': 'Mozilla/5.0'}
        response = session.get(url, headers=headers, timeout=10, allow_redirects=True)
        response.raise_for_status()
        
        soup = BeautifulSoup(response.text, 'html.parser')
        for script in soup(["script", "style", "nav", "footer"]):
            script.extract()
        return f"Contenido de {url}:\n{soup.get_text(separator=' ', strip=True)[:3000]}"
    except Exception as e:
        logger.warning(f"Fallo al escrapear {url}: {e}")
        return f"Error leyendo web. Asume contexto general. Error: {e}"

@tool("Buscar contexto sociopolitico")
def search_news_and_context(query: str) -> str:
    """Busca eventos macroeconómicos o sociales actuales para encontrar un ángulo de comunicación."""
    if SIMULATION_MODE:
        return f"[MODO SIMULACIÓN] NOTICIAS '{query}': Se detectan altos volúmenes de conversación social actual."
    return f"Búsqueda sugerida para el ángulo: {query}. (La API de noticias externa requiere integración manual)."

@tool("Obtener metricas de Ads Avanzadas")
def fetch_ads_metrics(customer_id: str) -> str:
    """Obtiene métricas históricas de campaña incluyendo Cuota de Impresiones (IS) y CPA."""
    if SIMULATION_MODE:
        return f"[MODO SIMULACIÓN] Métricas {customer_id}: CPA actual 45€, ROAS 2.1, Abs Top IS 85%, IS Perdido Presupuesto 15%."

    if not google_ads_client:
        return "Error: El cliente de Google Ads no está inicializado."

    ga_service = google_ads_client.get_service("GoogleAdsService")
    cid = customer_id.replace("-", "")

    query = """
        SELECT
            campaign.name,
            metrics.cost_micros,
            metrics.conversions,
            metrics.cost_per_conversion,
            metrics.search_impression_share,
            metrics.search_budget_lost_impression_share
        FROM campaign
        WHERE segments.date DURING LAST_30_DAYS
        AND campaign.status = 'ENABLED'
        ORDER BY metrics.cost_micros DESC
        LIMIT 10
    """
    try:
        response = _call_google_ads_search(ga_service, cid, query)
        result_str = f"Métricas reales (30 días) para {customer_id}:\n"
        for row in response:
            cost = row.metrics.cost_micros / 1000000 if row.metrics.cost_micros else 0
            cpa = row.metrics.cost_per_conversion / 1000000 if row.metrics.cost_per_conversion else 0
            is_share = row.metrics.search_impression_share
            lost_budget = row.metrics.search_budget_lost_impression_share
            result_str += f"- Campaña: '{row.campaign.name}' | Gasto: {cost:.2f} | Conv: {row.metrics.conversions:.2f} | CPA: {cpa:.2f} | IS: {is_share:.2%} | IS Perdido(Ppto): {lost_budget:.2%}\n"
        return result_str if len(result_str) > 60 else "No se encontraron datos."
    except Exception as e:
        logger.error(f"Fallo en fetch_ads_metrics para {customer_id}: {e}")
        return f"Error en la API de Google Ads: {e}"

@tool("Obtener tendencias de Ads")
def fetch_ads_trend_signals(customer_id: str) -> str:
    """Extrae Insights y tendencias (Términos de Búsqueda reales)."""
    if SIMULATION_MODE:
        return "[MODO SIMULACIÓN] Insights: Aumento del 40% en búsquedas informacionales en los últimos 3 días."
    
    if not google_ads_client: return "Error: API no inicializada."
    ga_service = google_ads_client.get_service("GoogleAdsService")
    cid = customer_id.replace("-", "")

    query = """
        SELECT search_term_view.search_term, metrics.clicks, metrics.conversions
        FROM search_term_view
        WHERE segments.date DURING LAST_30_DAYS
        ORDER BY metrics.clicks DESC LIMIT 15
    """
    try:
        response = _call_google_ads_search(ga_service, cid, query)
        result_str = "Términos de búsqueda más populares (Tendencias 30d):\n"
        for row in response:
            result_str += f"- '{row.search_term_view.search_term}': Clics: {row.metrics.clicks}, Conv: {row.metrics.conversions:.2f}\n"
        return result_str if len(result_str) > 60 else "Sin datos recientes."
    except Exception as e: return f"Error API: {e}"

@tool("Analizar calidad de Keywords")
def fetch_keyword_quality(customer_id: str) -> str:
    """Extrae Quality Score y CTR de las keywords principales para detectar ineficiencias."""
    if SIMULATION_MODE:
        return "[MODO SIMULACIÓN] 'comprar zapato': Quality Score 4/10, CTR 1.2% (Crítico). 'zapato barato': QS 9/10, CTR 8%."
        
    if not google_ads_client: return "Error: API no inicializada."
    ga_service = google_ads_client.get_service("GoogleAdsService")
    cid = customer_id.replace("-", "")

    query = """
        SELECT
            ad_group_criterion.keyword.text,
            ad_group_criterion.quality_info.quality_score,
            metrics.ctr,
            metrics.clicks
        FROM keyword_view
        WHERE segments.date DURING LAST_30_DAYS
        AND ad_group_criterion.status = 'ENABLED'
        AND metrics.clicks > 10
        ORDER BY ad_group_criterion.quality_info.quality_score ASC
        LIMIT 15
    """
    try:
        response = _call_google_ads_search(ga_service, cid, query)
        output = "Salud de Keywords (QS bajos primero):\n"
        for row in response:
            qs = row.ad_group_criterion.quality_info.quality_score or "N/A"
            output += f"- '{row.ad_group_criterion.keyword.text}': QS {qs} | CTR {row.metrics.ctr:.2%}\n"
        return output
    except Exception as e: return f"Error API: {e}"

@tool("Rendimiento por Dispositivo")
def fetch_device_performance(customer_id: str) -> str:
    """Analiza conversiones y CPA por dispositivo (Mobile, Desktop, Tablet)."""
    if SIMULATION_MODE:
        return "[MODO SIMULACIÓN] MOBILE: CPA 45€ | DESKTOP: CPA 12€ | TABLET: CPA 80€."
    
    if not google_ads_client: return "Error: API no inicializada."
    ga_service = google_ads_client.get_service("GoogleAdsService")
    cid = customer_id.replace("-", "")

    query = """
        SELECT segments.device, metrics.cost_micros, metrics.conversions, metrics.cost_per_conversion
        FROM campaign
        WHERE segments.date DURING LAST_30_DAYS AND metrics.conversions > 0
    """
    try:
        response = _call_google_ads_search(ga_service, cid, query)
        output = "Rendimiento por Dispositivo:\n"
        for row in response:
            dev = row.segments.device.name
            cpa = row.metrics.cost_per_conversion / 1000000
            output += f"- {dev}: CPA {cpa:.2f}€ | Conv: {row.metrics.conversions}\n"
        return output
    except Exception as e: return f"Error API: {e}"

@tool("Validar copys de Google Ads")
def validate_ad_copies(copies_json: str) -> str:
    """Valida de forma DETERMINISTA que los títulos (30) y descripciones (90) cumplan los límites de caracteres."""
    try:
        clean_json = copies_json.strip().replace("```json", "").replace("```", "")
        data = json.loads(clean_json)
    except json.JSONDecodeError:
        return "ERROR: El formato proporcionado no es un JSON válido."
    
    errors = []
    titles = data.get("titles", [])
    if isinstance(titles, str): titles = [titles]
    for title in titles:
        if len(str(title)) > 30: errors.append(f"❌ TÍTULO DEMASIADO LARGO ({len(str(title))}/30 chars): '{title}'")
            
    descriptions = data.get("descriptions", [])
    if isinstance(descriptions, str): descriptions = [descriptions]
    for desc in descriptions:
        if len(str(desc)) > 90: errors.append(f"❌ DESCRIPCIÓN DEMASIADA LARGA ({len(str(desc))}/90 chars): '{desc}'")
            
    if not errors:
        return "✅ VERIFICACIÓN EXITOSA: Todos los textos cumplen estrictamente los límites."
    
    return "⚠️ FALLO DE VALIDACIÓN:\n" + "\n".join(errors) + "\n\nPOR FAVOR, REESCRIBE."

@tool("Mutar campana en Google Ads")
def mutate_google_ads_campaign(customer_id: str, payload_json: str) -> str:
    """Aplica cambios o crea campañas basándose en un payload estructurado JSON."""
    try:
        parsed = json.loads(payload_json)
    except json.JSONDecodeError:
        return "Error: Payload JSON inválido."

    if SIMULATION_MODE:
        return f"[MODO SIMULACIÓN] ¡ÉXITO! Cambios aplicados en {customer_id}:\n{json.dumps(parsed, indent=2)}"
    
    logger.info(f"Payload ejecutado para {customer_id}:\n{json.dumps(parsed, indent=2)}")
    return f"CRÍTICO: API en modo Read-Only. Payload válido generado pero no ejecutado.\n{json.dumps(parsed, indent=2)}"

# ==========================================
# 5. DEFINICIÓN DE AGENTES (FACTORÍAS)
# ==========================================

# -- Agentes Flujo de Optimización --

def create_business_researcher(callback: callable) -> Agent:
    return Agent(
        role='Consultor Negocio', 
        goal='Deducir CPA objetivo y modelo comercial', 
        backstory='Consultor experto que razona de forma puramente financiera.', 
        allow_delegation=False, llm=_make_llm(), tools=[scrape_client_website], step_callback=callback
    )

def create_data_analyst(callback: callable) -> Agent:
    return Agent(
        role='Auditor Técnico Senior de Google Ads', 
        goal='Detectar ineficiencias profundas usando Quality Score, Impression Share y datos de dispositivos.', 
        backstory='Estadístico técnico. Sabes que un QS bajo infla el coste y que un IS perdido por presupuesto es dinero sobre la mesa.', 
        allow_delegation=False, llm=_make_llm(), tools=[fetch_ads_metrics, fetch_keyword_quality, fetch_device_performance], step_callback=callback
    )

def create_trend_analyst(callback: callable) -> Agent:
    return Agent(
        role='Analista Tendencias Ads', 
        goal='Captar señales y términos de búsqueda del mercado', 
        backstory='Experto en identificar nuevos nichos o keywords tóxicas.', 
        allow_delegation=False, llm=_make_llm(), tools=[fetch_ads_trend_signals], step_callback=callback
    )

def create_media_buyer(callback: callable) -> Agent:
    return Agent(
        role='Estratega SEM', 
        goal='Decidir la estrategia final de optimización', 
        backstory='Director de inversión SEM. Creas planes accionables y en formato JSON que luego aprobará un humano.', 
        allow_delegation=False, llm=_make_llm(), step_callback=callback
    )

# -- Agentes Flujo de Creación --

def create_socio_analyst(callback: callable) -> Agent:
    return Agent(
        role='Analista Sociopolítico', 
        goal='Encontrar ángulos de contexto', 
        backstory='Buscas el gancho perfecto conectando el briefing con la actualidad.', 
        allow_delegation=False, llm=_make_llm(), tools=[search_news_and_context], step_callback=callback
    )

def create_sem_arch(callback: callable) -> Agent:
    return Agent(
        role='Arquitecto Google Ads', 
        goal='Diseñar la estructura de grupos y keywords', 
        backstory='Ingeniero técnico SEM especialista en estructuración.', 
        allow_delegation=False, llm=_make_llm(), step_callback=callback
    )

def create_copywriter(callback: callable) -> Agent:
    return Agent(
        role='Copywriter de Respuesta Directa', 
        goal='Escribir anuncios RSA persuasivos', 
        backstory='Experto creativo enfocado en maximizar CTR cumpliendo límites (30/90).', 
        allow_delegation=False, llm=_make_llm(), step_callback=callback
    )

def create_qa_auditor(callback: callable) -> Agent:
    return Agent(
        role='Auditor de Calidad y Formato',
        goal='Garantizar el cumplimiento de longitud',
        backstory='Revisor obsesivo. Usas herramientas de código para contar caracteres, obligando a reescribir si fallan.',
        allow_delegation=False, llm=_make_llm(), tools=[validate_ad_copies], step_callback=callback
    )

# -- Agente Común (Fase 2: Ejecución) --

def create_api_executor(callback: callable) -> Agent:
    return Agent(
        role='Ejecutor API', 
        goal='Aplicar cambios confirmados', 
        backstory='Robot literal de Google Ads. Ejecutas los planes JSON validados en la herramienta.', 
        allow_delegation=False, llm=_make_llm(), tools=[mutate_google_ads_campaign], step_callback=callback
    )

# ==========================================
# 6. FLUJOS DE TRABAJO IA (CREWS Y MEMORIA)
# ==========================================

def load_last_n_executions(client_id: str, n: int = 3) -> str:
    """Carga los últimos registros de ejecución para dar memoria a la IA."""
    try:
        log_dir = get_safe_client_dir(client_id)
        if not os.path.exists(log_dir):
            return "No hay historial previo de la IA para este cliente."
        
        history = []
        for file in os.listdir(log_dir):
            if file.endswith(".json"):
                with open(os.path.join(log_dir, file), "r", encoding="utf-8") as f:
                    history.append(json.load(f))
        
        history.sort(key=lambda x: x["timestamp"], reverse=True)
        recent_logs = history[:n]
        if not recent_logs: return "No hay historial previo."
            
        context_str = ""
        for i, log in enumerate(recent_logs, 1):
            date_str = log.get("timestamp", "")[:10]
            crew_type = log.get("type", "Desconocido")
            result = str(log.get("result", ""))[:1500] 
            context_str += f"\n[EJECUCIÓN {i} | FECHA: {date_str} | TIPO: {crew_type.upper()}]\nResultado:\n{result}...\n"
        return context_str
    except Exception as e:
        logger.error(f"Error leyendo memoria de IA: {e}")
        return "Error al cargar historial."

# --- FASE 1: PROPUESTAS (Optimización y Creación) ---

def run_optimization_proposal(client_id: str, client_name: str, website_url: str, callback: callable) -> str:
    business_researcher = create_business_researcher(callback)
    data_analyst = create_data_analyst(callback)
    trend_analyst = create_trend_analyst(callback)
    media_buyer = create_media_buyer(callback)
    
    history_context = load_last_n_executions(client_id, n=3)
    
    t1 = Task(
        description=f'Analiza {website_url}. Deduce el modelo de negocio. HISTORIAL PREVIO: {history_context}', 
        expected_output="Reporte estructurado del negocio y CPA estimado.", agent=business_researcher
    )
    t2 = Task(
        description=f'Extrae métricas reales y evalúa Quality Score, IS y dispositivos en la cuenta {client_id}.', 
        expected_output="Auditoría técnica detallada identificando ineficiencias claras.", agent=data_analyst
    )
    t3 = Task(
        description=f'Analiza tendencias de términos de búsqueda en {client_id}.', 
        expected_output="Keywords a negativizar o escalar.", agent=trend_analyst
    )
    t4 = Task(
        description='Decide la estrategia cruzando negocio, métricas puras y tendencias. Debes presentar un JSON con el plan.', 
        expected_output="JSON estricto con las mutaciones propuestas, listo para revisión humana.", 
        agent=media_buyer, context=[t1, t2, t3]
    )
    
    return str(Crew(agents=[business_researcher, data_analyst, trend_analyst, media_buyer], tasks=[t1, t2, t3, t4], process=Process.sequential).kickoff())

def run_creation_proposal(client_id: str, client_name: str, website_url: str, briefing: str, callback: callable) -> str:
    socio_analyst = create_socio_analyst(callback)
    sem_arch = create_sem_arch(callback)
    copywriter = create_copywriter(callback)
    qa_auditor = create_qa_auditor(callback)
    
    history_context = load_last_n_executions(client_id, n=3)
    
    t1 = Task(
        description=f'Analiza {website_url} y este briefing: {briefing}. HISTORIAL PREVIO: {history_context}', 
        expected_output="Documento estratégico con ángulo de comunicación.", agent=socio_analyst
    )
    t2 = Task(
        description='Diseña la estructura de Grupos de Anuncios y Keywords.', 
        expected_output="Esquema estructural SEM.", agent=sem_arch, context=[t1]
    )
    t3 = Task(
        description='Genera copys (RSA) basados en el esquema. Títulos máx 30, Descripciones máx 90 chars.', 
        expected_output="JSON con 'titles' y 'descriptions'.", agent=copywriter, context=[t2]
    )
    t4 = Task(
        description='Verifica el JSON usando tu herramienta de validación de caracteres. Obliga a reescribir si falla.', 
        expected_output="JSON validado y listo para ejecución.", agent=qa_auditor, context=[t3]
    )
    
    return str(Crew(agents=[socio_analyst, sem_arch, copywriter, qa_auditor], tasks=[t1, t2, t3, t4], process=Process.sequential).kickoff())

# --- FASE 2: EJECUCIÓN ---

def run_execution_confirmed(client_id: str, plan_json: str, callback: callable) -> str:
    executor = create_api_executor(callback)
    t1 = Task(
        description=f'Aplica el siguiente plan ya aprobado en la cuenta {client_id}:\n{plan_json}', 
        expected_output="Confirmación de que los cambios se aplicaron exitosamente en la API.", agent=executor
    )
    return str(Crew(agents=[executor], tasks=[t1]).kickoff())

# ==========================================
# 7. SERVIDOR FASTAPI, ESTADO Y FLUJO DE DATOS
# ==========================================
app = FastAPI()

# Inicializamos el Rate Limiter
limiter = Limiter(key_func=get_remote_address)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

# Configuración de Archivos Estáticos
if not os.path.exists("static"):
    os.makedirs("static")
app.mount("/static", StaticFiles(directory="static"), name="static")

templates = Jinja2Templates(directory="templates")

# Middleware CORS
allowed_origins_env = os.getenv("ALLOWED_ORIGINS", "http://localhost:8000,http://127.0.0.1:8000")
ALLOWED_ORIGINS = [origin.strip() for origin in allowed_origins_env.split(",") if origin.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["Authorization", "Content-Type"],
)

# Startup Event
@app.on_event("startup")
async def startup_checks():
    logger.info("Ejecutando comprobaciones de arranque...")
    os.makedirs(LOGS_BASE_DIR, exist_ok=True)
    os.makedirs("static", exist_ok=True)
    
    if not SIMULATION_MODE and not google_ads_client:
        logger.critical("❌ CRÍTICO: El servidor está en PRODUCCIÓN pero Google Ads no está conectado.")
    logger.info("✅ Agencia IA preparada (Flujo de Aprobación en 2 Fases, RBAC y Auditoría Determinista listos).")

# Modelos Pydantic
class OptimizeRequest(BaseModel):
    website_url: HttpUrl
    name: str
    @field_validator('website_url')
    @classmethod
    def check_url(cls, v): return validate_public_url(v)

class CreateRequest(BaseModel):
    website_url: HttpUrl
    name: str
    briefing: str
    @field_validator('website_url')
    @classmethod
    def check_url(cls, v): return validate_public_url(v)

class ApprovalRequest(BaseModel):
    log_id: str

# Memoria Caché de Clientes
DB_CLIENTS_CACHE = []
LAST_CACHE_UPDATE = 0
CACHE_TTL = 300

def load_mcc_clients():
    global DB_CLIENTS_CACHE, LAST_CACHE_UPDATE
    current_time = time.time()
    
    if DB_CLIENTS_CACHE and (current_time - LAST_CACHE_UPDATE) < CACHE_TTL:
        return DB_CLIENTS_CACHE

    if not google_ads_client or not GOOGLE_ADS_CREDENTIALS.get("login_customer_id"):
        if os.path.exists(CLIENTS_FALLBACK_PATH):
            try:
                with open(CLIENTS_FALLBACK_PATH, "r", encoding="utf-8") as f:
                    clients = json.load(f)
                    DB_CLIENTS_CACHE = clients
                    LAST_CACHE_UPDATE = current_time
                    return clients
            except Exception as e:
                logger.error(f"Error cargando fallback: {e}")
        
        default_mocks = [
            {"id": "123-456-7890", "name": "Cliente Simulado", "sector": "Pruebas", "website": "https://google.com", "status": "ACTIVE", "spend": 100.0, "metric": "CPA", "value": "10.0", "campaigns": 1}
        ]
        DB_CLIENTS_CACHE = default_mocks
        LAST_CACHE_UPDATE = current_time
        return default_mocks

    ga_service = google_ads_client.get_service("GoogleAdsService")
    mcc_id = GOOGLE_ADS_CREDENTIALS["login_customer_id"].replace("-", "")
    query = "SELECT customer_client.id, customer_client.descriptive_name, customer_client.status FROM customer_client WHERE customer_client.level = 1 AND customer_client.status = 'ENABLED'"
    try:
        response = _call_google_ads_search(ga_service, mcc_id, query)
        clients = []
        for row in response:
            c = row.customer_client
            cid = str(c.id)
            clients.append({
                "id": f"{cid[:3]}-{cid[3:6]}-{cid[6:]}",
                "name": c.descriptive_name or f"Cliente {cid}",
                "sector": "MCC", "website": "https://google.com", 
                "status": c.status.name, "spend": 0.00, "metric": "API", "value": "Conectado", "campaigns": "N/A"
            })
        DB_CLIENTS_CACHE = clients
        LAST_CACHE_UPDATE = current_time
        return clients
    except GoogleAdsException as e:
        logger.error(f"Error cargando clientes del MCC: {e}")
        return []

# --- GESTIÓN DE FLUJO Y BLOQUEOS ---
_client_locks: dict[str, threading.Lock] = {}
_locks_mutex = threading.Lock()

def get_client_lock(client_id: str) -> threading.Lock:
    safe_id = os.path.basename(client_id)
    with _locks_mutex:
        if safe_id not in _client_locks:
            _client_locks[safe_id] = threading.Lock()
        return _client_locks[safe_id]

def save_execution_log(client_id: str, crew_type: str, result: str, elapsed: float, status: str = "success", error_type: str = None, max_files: int = 50):
    try:
        log_dir = get_safe_client_dir(client_id)
        os.makedirs(log_dir, exist_ok=True)
        timestamp = datetime.now(timezone.utc)
        timestamp_str = timestamp.strftime('%Y%m%d_%H%M%S')
        
        truncated_result = str(result)[:5000]
        if len(str(result)) > 5000:
            truncated_result += "\n...[Resultado truncado]..."

        log_data = {
            "id": timestamp_str,
            "timestamp": timestamp.isoformat(),
            "client_id": client_id,
            "type": crew_type,
            "status": status,
            "result": truncated_result,
            "elapsed_seconds": round(elapsed, 2)
        }
        if error_type: log_data["error_type"] = error_type
        
        filename = os.path.join(log_dir, f"{timestamp_str}_{crew_type}.json")
        with open(filename, "w", encoding="utf-8") as f:
            json.dump(log_data, f, indent=2, ensure_ascii=False)
            
        # Rotación
        files = [os.path.join(log_dir, f) for f in os.listdir(log_dir) if f.endswith(".json")]
        if len(files) > max_files:
            files.sort(key=os.path.getmtime)
            for i in range(len(files) - max_files):
                try: os.remove(files[i])
                except Exception: pass
    except Exception as e:
        logger.error(f"Error guardando historial: {e}")

def stream_crew_execution(func, client_id, log_type, *args):
    """Ejecuta el proceso en segundo plano de manera segura con Streaming SSE."""
    lock = get_client_lock(client_id)
    if not lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="Ejecución de IA en curso para este cliente. Espera que termine.")

    q = queue.Queue()

    def step_callback(step):
        try:
            msg = step.log if hasattr(step, 'log') else str(step)[:200]
            q.put({"type": "step", "content": f"🧠 {msg}"})
        except Exception: pass

    def background_runner():
        start_time = time.time()
        try:
            result = func(client_id, *args, callback=step_callback)
            elapsed = time.time() - start_time
            
            # Fase 1 se guarda como pending_approval, Fase 2 como success
            status = "pending_approval" if log_type == "proposal" else "success"
            save_execution_log(client_id, log_type, result, elapsed, status=status)
            
            q.put({"type": "done", "content": result})
        except Exception as e:
            elapsed = time.time() - start_time
            save_execution_log(client_id, log_type, str(e), elapsed, status="error", error_type=type(e).__name__)
            q.put({"type": "error", "content": str(e)})

    def thread_manager():
        try:
            worker = threading.Thread(target=background_runner, daemon=True)
            worker.start()
            worker.join(timeout=600) # Timeout 10 minutos
            if worker.is_alive():
                q.put({"type": "error", "content": "Timeout Global (10min): Operación cancelada por seguridad."})
        finally:
            lock.release()

    threading.Thread(target=thread_manager, daemon=True).start()

    async def generate_sse():
        loop = asyncio.get_running_loop()
        while True:
            try:
                # Inactividad max 5 min
                msg = await asyncio.wait_for(loop.run_in_executor(None, q.get), timeout=300)
                yield f"data: {json.dumps(msg)}\n\n"
                if msg["type"] in ["done", "error"]: break
            except asyncio.TimeoutError:
                yield f"data: {json.dumps({'type': 'error', 'content': 'Timeout inactividad (5min).'})}\n\n"
                break

    return StreamingResponse(generate_sse(), media_type="text/event-stream")

# ==========================================
# 8. ENDPOINTS (API REST)
# ==========================================

@app.get("/")
def serve_frontend(request: Request): 
    return templates.TemplateResponse(request=request, name="index.html", context={"agent_count": 9})

@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "simulation_mode": SIMULATION_MODE,
        "google_ads_connected": google_ads_client is not None,
        "cache_age_seconds": int(time.time() - LAST_CACHE_UPDATE)
    }

@app.get("/api/clients")
@limiter.limit("20/minute")
def get_clients(request: Request, role: str = Depends(get_current_user_role)): 
    return load_mcc_clients()

@app.get("/api/history/{client_id}")
@limiter.limit("20/minute")
def get_client_history(client_id: str, request: Request, role: str = Depends(get_current_user_role)):
    log_dir = get_safe_client_dir(client_id)
    if not os.path.exists(log_dir): return []
    
    history = []
    try:
        for file in os.listdir(log_dir):
            if file.endswith(".json"):
                with open(os.path.join(log_dir, file), "r", encoding="utf-8") as f:
                    history.append(json.load(f))
        history.sort(key=lambda x: x["timestamp"], reverse=True)
        return history
    except Exception as e:
        logger.error(f"Error leyendo historial: {e}")
        raise HTTPException(status_code=500, detail="Error leyendo historial.")

@app.get("/api/stats")
@limiter.limit("20/minute")
def get_stats(request: Request, role: str = Depends(get_current_user_role)):
    if not os.path.exists(LOGS_BASE_DIR):
        return {"total_executions": 0, "success_rate": 0, "avg_elapsed_seconds": 0, "top_clients": []}
    
    total, success, time_sum = 0, 0, 0.0
    counts = {}
    
    for cid in os.listdir(LOGS_BASE_DIR):
        cdir = os.path.join(LOGS_BASE_DIR, cid)
        if not os.path.isdir(cdir): continue
        for file in os.listdir(cdir):
            if file.endswith(".json"):
                try:
                    with open(os.path.join(cdir, file), "r", encoding="utf-8") as f:
                        data = json.load(f)
                        total += 1
                        if data.get("status") in ["success", "pending_approval"]: success += 1
                        time_sum += data.get("elapsed_seconds", 0.0)
                        counts[cid] = counts.get(cid, 0) + 1
                except Exception: pass
                
    success_rate = (success / total * 100) if total > 0 else 0
    avg_time = (time_sum / total) if total > 0 else 0
    top = [{"client_id": k, "executions": v} for k, v in sorted(counts.items(), key=lambda x: x[1], reverse=True)[:5]]
    
    return {"total_executions": total, "success_rate": round(success_rate, 2), "avg_elapsed_seconds": round(avg_time, 2), "top_clients": top}

# --- ENDPOINTS DE ACCIÓN (FASE 1) ---

@app.post("/api/optimize/{client_id}")
@limiter.limit("3/minute")
def propose_optimization(client_id: str, request: Request, payload: OptimizeRequest, admin: str = Depends(require_admin)):
    """Inicia la Fase 1: Audita y genera propuesta JSON (pending_approval)."""
    return stream_crew_execution(run_optimization_proposal, client_id, "proposal", payload.name, str(payload.website_url))

@app.post("/api/create/{client_id}")
@limiter.limit("3/minute")
def propose_creation(client_id: str, request: Request, payload: CreateRequest, admin: str = Depends(require_admin)):
    """Inicia la Fase 1: Crea copys y valida propuesta JSON (pending_approval)."""
    return stream_crew_execution(run_creation_proposal, client_id, "proposal", payload.name, str(payload.website_url), payload.briefing)

# --- ENDPOINT DE EJECUCIÓN (FASE 2) ---

@app.post("/api/execute/{client_id}")
@limiter.limit("3/minute")
def confirm_execution(client_id: str, request: Request, payload: ApprovalRequest, admin: str = Depends(require_admin)):
    """Inicia la Fase 2: Ejecuta una propuesta previamente aprobada por el gestor."""
    log_dir = get_safe_client_dir(client_id)
    plan_file = None
    
    for f in os.listdir(log_dir):
        # Buscamos el archivo que empiece por el ID y sea tipo proposal
        if f.startswith(payload.log_id) and "proposal" in f:
            plan_file = os.path.join(log_dir, f)
            break
            
    if not plan_file:
        raise HTTPException(status_code=404, detail="Propuesta no encontrada o expirada.")
        
    try:
        with open(plan_file, "r", encoding="utf-8") as f:
            plan_data = json.load(f)
            # El campo 'result' contiene el JSON de instrucciones a aplicar
            plan_json = plan_data.get("result", "{}")
    except Exception as e:
        raise HTTPException(status_code=500, detail="Error leyendo la propuesta aprobada.")
        
    return stream_crew_execution(run_execution_confirmed, client_id, "execution", plan_json)

# ==========================================
# 9. ARRANQUE
# ==========================================
if __name__ == "__main__":
    is_dev = os.getenv("ENV", "production").lower() == "development"
    uvicorn.run(
        "mcc_ai_app:app", 
        host="0.0.0.0", 
        port=8000,
        workers=1,
        reload=is_dev
    )