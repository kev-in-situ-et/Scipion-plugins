# -*- coding: utf-8 -*-
import os
from pyworkflow.protocol.params import PointerParam, FloatParam
from pwem.protocols import EMProtocol
from tomo.objects import SetOfCoordinates3D, Coordinate3D

class PyTomCleanDuplicates(EMProtocol):
    """
    Remove duplicate particles (from overpicking) per-tomogram,
    keeping only the candidate with the highest template matching score.
    """
    _label = 'clean duplicates per tomogram'

    @classmethod
    def validateInstallation(cls):
        return []

    def _defineParams(self, form):
        form.addSection(label='Input')
        form.addParam('inputCoords3D', PointerParam, pointerClass='SetOfCoordinates3D',
                      label='Input Coordinates', help='Select the coordinates set to clean.')
        
        form.addSection(label='Cleaning Parameters')
        form.addParam('minDistance', FloatParam, default=13.0,
                      label='Min Distance (nm)', help='Minimum distance in nanometers. Coordinates closer than this inside the same tomogram will be filtered out, retaining only the one with the highest template matching cross-correlation score.')

    def _insertAllSteps(self):
        self._insertFunctionStep(self.cleanStep)

    def cleanStep(self):
        coords_orig = self.inputCoords3D.get()
        sRate = coords_orig.getSamplingRate()
        min_dist_nm = self.minDistance.get()
        min_dist_pix = (min_dist_nm * 10.0) / sRate
        
        output_coords = SetOfCoordinates3D(filename=self._getPath('coordinates3d.sqlite'))
        output_coords.copyInfo(coords_orig)
        output_coords.setPrecedents(coords_orig.getPrecedents())
        
        # Group coordinates by tomo_id
        tomo_coords = {}
        for c in coords_orig.iterCoordinates():
            tomo_id = None
            if hasattr(c, '_tomoId') and c._tomoId.get() is not None:
                tomo_id = c._tomoId.get()
            elif hasattr(c, 'getTomoId') and c.getTomoId() is not None:
                tomo_id = c.getTomoId()
            elif hasattr(c, 'getVolName') and c.getVolName() is not None:
                tomo_id = c.getVolName()
            else:
                tomo_id = 'unknown'
            if tomo_id not in tomo_coords:
                tomo_coords[tomo_id] = []
            tomo_coords[tomo_id].append(c.clone())
            
        self.info("DEBUG - tomo_coords unique keys: %s" % list(tomo_coords.keys()))
            
        total_count = 0
        kept_count = 0
        
        for tomo_id, coords in tomo_coords.items():
            # Sort by score descending to keep the highest-scoring candidate
            coords.sort(key=lambda x: x.getScore() if hasattr(x, 'getScore') and x.getScore() is not None else 0.0, reverse=True)
            
            kept_tomo = []
            for c in coords:
                x, y, z = c._x.get(), c._y.get(), c._z.get()
                is_duplicate = False
                for k in kept_tomo:
                    kx, ky, kz = k._x.get(), k._y.get(), k._z.get()
                    dist = ((x - kx)**2 + (y - ky)**2 + (z - kz)**2)**0.5
                    if dist < min_dist_pix:
                        is_duplicate = True
                        break
                if not is_duplicate:
                    kept_tomo.append(c)
                    c.setObjId(None)
                    output_coords.append(c)
                    kept_count += 1
                total_count += 1
                
        self._defineOutputs(outputCoordinates=output_coords)
        output_coords.write()
        output_coords.close()
        self.info("Cleaned duplicates per tomogram: Kept %d / %d coordinates (min distance: %.2f nm)." % (kept_count, total_count, min_dist_nm))

    def _summary(self):
        if hasattr(self, 'outputCoordinates'):
            return [f"Kept {self.outputCoordinates.getSize()} coordinates after per-tomogram duplicate cleaning."]
        return ["Cleaning duplicates..."]
