"""Ideal serial decoding, uniform event arrival and no capture overhead."""


def latency(tokens=56, tokens_per_second=205):
    seconds = tokens / tokens_per_second
    return {
        "actions_per_second": 1 / seconds,
        "command_ms": 1000 * seconds,
        "mean_response_ms": 1500 * seconds,
        "worst_response_ms": 2000 * seconds,
    }


if __name__ == "__main__":
    for key, value in latency().items():
        print(f"{key:24} {value:8.2f}")
