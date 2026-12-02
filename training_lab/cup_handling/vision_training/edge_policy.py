"""Camera-clear metering pose and measured cup-order evaluation."""
import math
from random_cup_cell import RandomCupCell


class EdgeCupCell(RandomCupCell):
    def order(self,case,camera,threshold,model,collect=False):
        self.audit_names = case["sequence"]
        self.scans = []
        self.do_measure = getattr(self, "measure_cameras", False)
        result = super().order(case,camera,threshold,model,collect)
        result["scans"] = self.scans
        return result

    def capture(self):
        if self.model and self.model.get("clear_stock_view",False):
            # Keep the original reset. Move only the robot, counting all motion time.
            self.move(.95,[.43,.195,.32])
        image,found=super().capture()
        if self.do_measure:
            self.scans.append({n:{"estimated":self.stock_xy[n].tolist(),
                                  "measured":self.sample(n)["xyz"][:2],
                                  "error_mm":1000*math.dist(self.stock_xy[n],self.sample(n)["xyz"][:2])}
                               for n in self.audit_names if n in found and n in self.stock_xy})
        return image,found
