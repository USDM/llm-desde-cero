// Imprime docs/libro/libro.html a PDF con Chromium (Playwright): A4, número de página abajo, marcadores.
// Uso: node scripts/libro/imprimir.mjs entrada.html salida.pdf
// Necesita Playwright (NODE_PATH con playwright) y, si el sistema no trae sus librerías, LD_LIBRARY_PATH.
import { createRequire } from 'node:module'
// Los módulos ESM no miran NODE_PATH: se resuelve playwright a mano desde esa carpeta.
const require = createRequire((process.env.NODE_PATH || process.cwd()) + '/')
const { chromium } = require('playwright')
const [entrada, salida] = process.argv.slice(2)
const navegador = await chromium.launch({ executablePath: process.env.CHROMIUM || undefined })
const pagina = await navegador.newPage()
await pagina.goto('file://' + entrada, { waitUntil: 'load' })
await pagina.pdf({
  path: salida, format: 'A4', printBackground: true, preferCSSPageSize: true, outline: true, tagged: true,
  displayHeaderFooter: true,
  headerTemplate: '<div style="width:100%;font-size:7px;color:#999;font-family:sans-serif;padding:0 19mm;text-align:right">Un modelo de lenguaje desde cero</div>',
  footerTemplate: '<div style="width:100%;font-size:8px;color:#777;font-family:sans-serif;text-align:center"><span class="pageNumber"></span></div>',
})
await navegador.close()
console.log('PDF escrito en ' + salida)
