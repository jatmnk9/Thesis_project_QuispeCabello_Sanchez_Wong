// Datos de ejemplo y presets representativos para el modo demostración
export const PRESET_URLS = [
  {
    name: "Mapfre Perú - Sede Santiago de Surco",
    shortName: "Mapfre Surco",
    badge: "Sede Principal",
    url: "https://maps.app.goo.gl/BXgXGhcpcoNQbk91A",
    description: "Evaluación de atención presencial y liquidación de siniestros."
  },
  {
    name: "Rímac Seguros - Sede San Isidro",
    shortName: "Rímac San Isidro",
    badge: "Centro de Atención",
    url: "https://maps.google.com/?cid=12345678901234567890",
    description: "Opiniones sobre seguros vehiculares y de salud EPS."
  },
  {
    name: "Pacífico Seguros - Sede Miraflores",
    shortName: "Pacífico Miraflores",
    badge: "Sede Corporativa",
    url: "https://maps.google.com/?cid=98765432109876543210",
    description: "Calificaciones de cartas de garantía y canales digitales."
  },
  {
    name: "Interseguro - Sede Lima Centro",
    shortName: "Interseguro",
    badge: "Oficina Comercial",
    url: "https://maps.google.com/?cid=11223344556677889900",
    description: "Reseñas de rentas vitalicias y pólizas de vida."
  }
];

export const DEMO_REVIEWS = [
  {
    name: "Carlos Mendoza P.",
    review: "Excelente atención en el área de siniestros. Mi trámite de choque vehicular fue atendido y aprobado en menos de 48 horas sin trabas administrativas.",
    estrellas: 5,
    review_date: "Hace 2 semanas",
    prediccion_beto: "positivo",
    prediccion_lexicon: "positivo",
    emocion_dominante: "Alegría / Confianza",
    aspecto: "Atención y Liquidación"
  },
  {
    name: "Mariana Silva R.",
    review: "El trámite del reembolso de gastos médicos demoró casi un mes y la plataforma web presentó caídas continuas al cargar comprobantes.",
    estrellas: 2,
    review_date: "Hace 1 mes",
    prediccion_beto: "negativo",
    prediccion_lexicon: "negativo",
    emocion_dominante: "Inconformidad / Espera",
    aspecto: "Reembolsos y Plataforma"
  },
  {
    name: "Jorge Luis Alarcón",
    review: "La atención en ventanilla fue adecuada y resolvieron consultas de póliza, aunque el tiempo en sala de espera superó el turno asignado.",
    estrellas: 3,
    review_date: "Hace 3 semanas",
    prediccion_beto: "neutro",
    prediccion_lexicon: "neutro",
    emocion_dominante: "Neutralidad Operativa",
    aspecto: "Tiempo de Espera"
  },
  {
    name: "Patricia Huamán G.",
    review: "Muy buena cobertura en clínica afiliada. La emisión de la carta de garantía para intervención quirúrgica fue autorizada oportunamente.",
    estrellas: 5,
    review_date: "Hace 1 mes",
    prediccion_beto: "positivo",
    prediccion_lexicon: "positivo",
    emocion_dominante: "Tranquilidad / Confianza",
    aspecto: "Red de Clínicas"
  },
  {
    name: "Rodrigo Morales V.",
    review: "Dificultad prolongada para comunicarse con la central de emergencias telefónicas durante el fin de semana.",
    estrellas: 1,
    review_date: "Hace 2 meses",
    prediccion_beto: "negativo",
    prediccion_lexicon: "negativo",
    emocion_dominante: "Disconformidad",
    aspecto: "Central Telefónica"
  },
  {
    name: "Fiorella Castro T.",
    review: "Buena disposición en la orientación sobre condiciones de renovación de póliza vehicular y deducibles aplicables.",
    estrellas: 4,
    review_date: "Hace 3 meses",
    prediccion_beto: "positivo",
    prediccion_lexicon: "positivo",
    emocion_dominante: "Satisfacción",
    aspecto: "Asesoría Comercial"
  }
];

export const DEMO_RESULTS = {
  status: "success",
  is_demo: true,
  entity_name: "Mapfre Perú - Sede Santiago de Surco",
  total_reviews: 73,
  average_rating: 3.9,
  satisfaction_score: 74,
  agreement_rate: 88,
  sentiment_summary: {
    positive: 46,
    positive_pct: 63,
    neutral: 10,
    neutral_pct: 14,
    negative: 17,
    negative_pct: 23
  },
  dimensions: [
    { name: "Atención Presencial y Asesoría", score: 84, status: "Alta Satisfacción" },
    { name: "Cobertura y Red Médica / Clínicas", score: 76, status: "Favorable" },
    { name: "Portal Digital y Gestión de Trámites", score: 62, status: "Aceptable" },
    { name: "Tiempos de Liquidación y Reembolsos", score: 51, status: "Área Crítica" }
  ],
  emotions: [
    { name: "Confianza / Satisfacción", pct: 62, color: "#10b981" },
    { name: "Neutralidad / Consultas", pct: 15, color: "#f59e0b" },
    { name: "Inconformidad / Tiempos de Espera", pct: 23, color: "#f43f5e" }
  ],
  lexicon_analysis: DEMO_REVIEWS,
  beto_analysis: DEMO_REVIEWS
};
