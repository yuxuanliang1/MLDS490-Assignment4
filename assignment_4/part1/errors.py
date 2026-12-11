"""A numerical fit failure, distinct from a valid zero objective."""


class NonFiniteFit(FloatingPointError):
    def __init__(self, stage, *, epoch=None, updates=None):
        self.stage = stage
        self.epoch = epoch
        self.updates = updates
        super().__init__(f"Non-finite value during {stage}, epoch={epoch}, updates={updates}")

    def record(self):
        return {"stage": self.stage, "epoch": self.epoch, "updates": self.updates, "message": str(self)}
