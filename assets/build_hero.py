"""Write assets/hero.svg (standard SVG text, no external assets required)."""
from pathlib import Path

OUT = Path(__file__).with_name("hero.svg")


def main():
    svg = '''<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="420" viewBox="0 0 1280 420" role="img" aria-labelledby="t d">
<title id="t">Raw2Env: verified environments for student models</title>
<desc id="d">From raw records to a checked environment, to a trained student model. Measured results: D minus A plus 7.7 points, C minus B plus 1.65 points, 109 released LoRA adapters.</desc>
<rect width="1280" height="420" rx="20" fill="#f8f7f3"/>
<rect x="0" y="0" width="14" height="420" rx="7" fill="#2747ff"/>
<text x="56" y="86" font-family="Geist, Helvetica Neue, Arial, sans-serif" font-size="20" font-weight="600" fill="#5d6068">GLASA LAB · RAW2ENV</text>
<text x="54" y="184" font-family="Geist, Helvetica Neue, Arial, sans-serif" font-size="96" font-weight="300" letter-spacing="-4" fill="#0c0d10">Raw2Env</text>
<text x="57" y="232" font-family="Georgia, Times, serif" font-size="29" fill="#0c0d10">Do verified environments teach?</text>
<text x="57" y="274" font-family="Geist, Helvetica Neue, Arial, sans-serif" font-size="17" fill="#5d6068">Two controlled studies across four domains, with 109 released LoRA adapters.</text>
<g font-family="Geist, Helvetica Neue, Arial, sans-serif">
  <rect x="58" y="318" width="270" height="62" rx="10" fill="#ffffff" stroke="#dcdbd3"/>
  <text x="78" y="344" font-size="13" fill="#5d6068">PREMISE · D − A</text>
  <text x="78" y="368" font-size="22" font-weight="600" fill="#2747ff">+7.7 points</text>
  <rect x="348" y="318" width="270" height="62" rx="10" fill="#ffffff" stroke="#dcdbd3"/>
  <text x="368" y="344" font-size="13" fill="#5d6068">MAIN · C − B</text>
  <text x="368" y="368" font-size="22" font-weight="600" fill="#2747ff">+1.65 points</text>
  <rect x="638" y="318" width="270" height="62" rx="10" fill="#ffffff" stroke="#dcdbd3"/>
  <text x="658" y="344" font-size="13" fill="#5d6068">BUILDER YIELD</text>
  <text x="658" y="368" font-size="22" font-weight="600" fill="#2747ff">27.7% vs 20.6%</text>
</g>
<g transform="translate(958 70)">
  <rect width="270" height="280" rx="16" fill="#0c0d10"/>
  <circle cx="56" cy="70" r="26" fill="#2747ff" opacity=".9"/>
  <circle cx="135" cy="70" r="26" fill="#2747ff" opacity=".6"/>
  <circle cx="214" cy="70" r="26" fill="#2747ff" opacity=".35"/>
  <path d="M56 210 L135 160 L214 210" stroke="#f8f7f3" stroke-width="3" fill="none" opacity=".7"/>
  <path d="M56 240 L135 190 L214 240" stroke="#f8f7f3" stroke-width="2" fill="none" opacity=".35"/>
  <text x="26" y="274" font-family="Geist, Helvetica Neue, Arial, sans-serif" font-size="14" fill="#f8f7f3">raw → verified → student</text>
</g>
</svg>
'''
    OUT.write_text(svg)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
