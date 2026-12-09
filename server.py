from http.server import BaseHTTPRequestHandler, HTTPServer
import urllib.parse
import numpy as np

from rank import SOFT, build_feature_vector, compact_fields, display_fields, get_car_by_id, rank

class CarRankHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        params = urllib.parse.parse_qs(parsed.query)

        mode = params.get("mode", ["1"])[0]
        display = params.get("display", ["1"])[0]
        size = int(params.get("size", ["10"])[0])
        target_id = params.get("target_id", [""])[0]

        weight_inputs = ""
        weights = {}
        for field, (default_w, _) in SOFT.items():
            val = float(params.get(f"w_{field}", [default_w])[0])
            weights[field] = val
            weight_inputs += f'<label>{field}: <input type="number" step="0.1" name="w_{field}" value="{val}"></label><br>'

        output_html = ""
        if params:
            fields = compact_fields if display == "2" else display_fields
            hard_filters = {}  

            if mode == "1":
                pref = np.array([weights[f] for f in SOFT])
                results = rank(pref, size, weights, hard_filters)
                output_html = self.render_table(results, fields)
            elif mode == "2" and target_id.isdigit():
                tid = int(target_id)
                target_car = get_car_by_id(tid)
                if target_car:
                    default_w = {f: w for f, (w, _) in SOFT.items()}
                    target_vec = build_feature_vector(target_car, default_w)
                    results = rank(target_vec, size, default_w, hard_filters, exclude_id=tid)
                    output_html = self.render_table(results, fields)
                else:
                    output_html = f"<p>Car ID {tid} not found.</p>"

        html = f"""<!DOCTYPE html>
        <html>
        <body style="font-family: sans-serif; max-width: 800px; margin: 2rem auto;">
            <h2>Car Ranking</h2>
            <form method="GET">
                Mode:
                <select name="mode">
                    <option value="1" {"selected" if mode=="1" else ""}>1 - Ranking</option>
                    <option value="2" {"selected" if mode=="2" else ""}>2 - Similar Cars</option>
                </select>
                Display:
                <select name="display">
                    <option value="1" {"selected" if display=="1" else ""}>1 - Default</option>
                    <option value="2" {"selected" if display=="2" else ""}>2 - Compact</option>
                </select>
                Results: <input type="number" name="size" value="{size}" min="1" style="width: 60px;">
                <hr>
                <h4>Mode 1: Feature Weights</h4>
                {weight_inputs}
                <h4>Mode 2: Target Car ID</h4>
                <input type="number" name="target_id" value="{target_id}">
                <br><br>
                <button type="submit">Run</button>
            </form>
            <hr>
            {output_html}
        </body>
        </html>"""

        self.send_response(200)
        self.send_header("Content-type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write(html.encode("utf-8"))

    def render_table(self, results, fields):
        headers = "".join(f"<th>{h}</th>" for h in ["ID", "Score", *fields])
        rows = ""
        for score, car_id, car in results:
            vals = [car.get(f) if isinstance(car, dict) else getattr(car, f, "") for f in fields]
            cells = "".join(f"<td>{v}</td>" for v in [car_id, f"{score:.4f}", *vals])
            rows += f"<tr>{cells}</tr>"
        return f"<table border='1' cellpadding='6' style='border-collapse: collapse;'><tr>{headers}</tr>{rows}</table>"

if __name__ == "__main__":
    print("Serving on http://localhost:8000")
    HTTPServer(("localhost", 8000), CarRankHandler).serve_forever()
