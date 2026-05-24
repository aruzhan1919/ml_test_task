import easyocr

reader = easyocr.Reader(["en"], gpu=True)
result = reader.readtext(
    "images/container_1.jpg", allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
)

print("\n=== Результат ===")
for bbox, text, confidence in result:
    print(f"Номер: {text.upper()} | Уверенность: {confidence:.2f}")
