"""Подсчёт отслеживаемых объектов при пересечении контрольной линии."""
from collections import Counter
from dataclasses import dataclass, field


@dataclass(frozen=True)
class CountEvent:
    track_id: int
    class_id: int
    bin_id: int
    x: float = 0.0
    y: float = 0.0


@dataclass
class _Track:
    side: int = 0
    votes: Counter = field(default_factory=Counter)


class LineCounter:
    """Линия x=position или y=position, координаты в долях кадра [0, 1].

    direction=1: движение в сторону роста координаты; -1: в обратную.
    Каждый ID учитывается один раз за сеанс. Смена ID трекером может
    привести к повторному подсчёту физического изделия.
    """

    def __init__(self, *, axis='y', position=0.5, direction=1, margin=0.02,
                 bins=None):
        if axis not in ('x', 'y') or direction not in (-1, 1):
            raise ValueError('Некорректная ось или направление')
        if not 0 < margin < min(position, 1 - position):
            raise ValueError('Линия и полоса допуска должны лежать в кадре')
        self.axis = axis
        self.position = position
        self.direction = direction
        self.margin = margin
        self.bins = dict(enumerate(range(1, 9))) if bins is None else dict(bins)
        self.reset()

    def reset(self):
        """Начало нового видео; ID трекера также должны быть сброшены."""
        self._tracks = {}
        self._counted = set()
        self._final_classes = {}
        self.counts = Counter()

    @property
    def total(self):
        return sum(self.counts.values())

    def is_counted(self, track_id):
        return track_id in self._counted

    def display_class(self, track_id, fallback):
        """Класс по голосам; после подсчёта класс события фиксируется."""
        if track_id in self._final_classes:
            return self._final_classes[track_id]
        track = self._tracks.get(track_id)
        return track.votes.most_common(1)[0][0] if track and track.votes else fallback

    def update(self, track_id, class_id, x, y):
        """Принимает ID, класс, нормированные координаты центра рамки.

        Возвращает событие сортировки либо None. Класс выбирается
        голосованием по наблюдениям до момента пересечения.
        """
        if track_id is None or track_id in self._counted:
            return None
        if class_id not in self.bins:
            raise ValueError(f'Неизвестный класс: {class_id}')
        if not (0 <= x <= 1 and 0 <= y <= 1):
            raise ValueError('Координаты должны лежать в [0, 1]')
        track = self._tracks.setdefault(track_id, _Track())
        track.votes[class_id] += 1
        coord = x if self.axis == 'x' else y
        if coord < self.position - self.margin:
            side = -1
        elif coord > self.position + self.margin:
            side = 1
        else:
            return None
        previous = track.side
        track.side = side
        if previous != -self.direction or side != self.direction:
            return None
        chosen = track.votes.most_common(1)[0][0]
        self._counted.add(track_id)
        self._final_classes[track_id] = chosen
        del self._tracks[track_id]
        self.counts[chosen] += 1
        return CountEvent(track_id, chosen, self.bins[chosen], x, y)
