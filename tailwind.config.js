/** @type {import('tailwindcss').Config} */
module.exports = {
  // Le decimos a Tailwind que escanee tu archivo Python para encontrar las clases que usaste en el HTML_CONTENT
  content: ["./mcc_ai_app.py"],
  theme: {
    extend: {
      colors: {
        google: {
          blue: '#4285F4',
          green: '#34A853',
          yellow: '#FBBC05',
          red: '#EA4335'
        }
      }
    }
  },
  plugins: [],
}