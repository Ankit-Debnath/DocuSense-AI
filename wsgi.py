"""
DocuSense-AI Production WSGI Entry Point
Initializes the Flask application factory.
Suitable for production WSGI servers such as Gunicorn (Linux/Render) and Waitress (Windows/Linux).

Usage:
  Linux / Render (Gunicorn):
    gunicorn --config gunicorn.conf.py wsgi:app

  Windows / Cross-platform (Waitress):
    waitress-serve --port=8000 wsgi:app
"""

from app import create_app

# Instantiate application factory
app = create_app()

if __name__ == "__main__":
    app.run()
