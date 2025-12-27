import cv2


def draw_predictions(image, boxes, labels, scores, class_names, score_threshold=0.5):
    result = image.copy()

    for box, label, score in zip(boxes, labels, scores):
        if score < score_threshold:
            continue

        x1, y1, x2, y2 = [int(v) for v in box]
        class_name = class_names[int(label)] if int(label) < len(class_names) else str(label)
        caption = f"{class_name} {score:.2f}"

        color = (0, 200, 255) if int(label) == 1 else (0, 255, 0)
        cv2.rectangle(result, (x1, y1), (x2, y2), color, 2)

        (text_w, text_h), _ = cv2.getTextSize(caption, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(result, (x1, y1 - text_h - 6), (x1 + text_w + 4, y1), color, -1)
        cv2.putText(result, caption, (x1 + 2, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

    return result
