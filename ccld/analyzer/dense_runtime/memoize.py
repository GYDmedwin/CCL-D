"""Reuse only an unsuccessful admission in an unchanged clock generation."""
def memoized(base):
    class RetryAfterCalibration(base):
        def slow(self,k,x,now,complete):
            # A queued prefix cannot vote in MultiRing.confirm. Keep every
            # eligibility check at completion, and preserve the entry anchors.
            if x.queued and not complete:
                return
            return super().slow(k,x,now,complete)

        def admission(self, k, x):
            version = getattr(self.clocks, "generation", None)
            # Entries are immutable after the last distinct rank enters.
            # Never keep a failed result across peer arrival or clock change.
            if version is None or len(x.entered) != self.worlds[k[0]]:
                return super().admission(k, x)
            if getattr(x, "failed_at_sync", None) == version:
                self.stats["deferred_admission"] += 1
                return
            super().admission(k, x)
            if x.cutoff is None:
                x.failed_at_sync = version
    return RetryAfterCalibration

def versioned(base):
    class ClockGeneration(base):
        generation=0
        def add(self, endpoint, sample):
            super().add(endpoint,sample)
            self.generation+=1
    return ClockGeneration
