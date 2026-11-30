"""Constant-speed carrier. The cup center crosses the nozzle's y coordinate mid pour."""
import numpy as np
from line_motion import Carrier, PERIOD


class ContinuousCarrier(Carrier):
    # 18 cm between cups and one cup presented every 9.6 seconds.
    transit_speed = Carrier.pitch / PERIOD
    alignment_s = 5.45
    max_speed = transit_speed

    def __init__(self, station):
        self.station = np.asarray(station, dtype=float)
        self.origins = np.tile(self.station, (self.count, 1))
        self.origins[:,1] -= self.pitch*np.arange(self.count) + self.alignment_s*self.transit_speed

    def location(self, t):
        return t*self.transit_speed, self.transit_speed

    def speed(self, t):
        return self.transit_speed
