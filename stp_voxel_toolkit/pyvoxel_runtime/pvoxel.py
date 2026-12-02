import os
import multiprocessing
from joblib import Parallel, delayed
import numpy as np
import meshWriter



VOXEL_PYTHON_VERSION = "3.9.6"
PYPRINT = 1
NUM_CORES = multiprocessing.cpu_count()

__version__ = VOXEL_PYTHON_VERSION
moduledir = os.path.dirname(os.path.realpath(__file__))


def Read_stl(filename):
    """
    pvoxel.Read_stl(filename)

    Read mesh data in the form of an <*.stl> file.
    
    Return a list value.
    """
    if not os.path.exists(filename):
        print(filename," does not exists !!!")
        return None
    
    stlformat = stlGetFormat(filename)

    if stlformat=='ascii':
        [coordV,coordN,stlname] = __READ_stlascii(filename)
    elif stlformat=='binary':
        [coordV,coordN] = __READ_stlbinary(filename)
        stlname = 'unnamed_object'
    return [coordV,coordN,stlname]

def stlGetFormat(filename):
    """
    pvoxel.stlGetFormat(filename)

    Get stl file format : ascii or binary.
    
    Return a string value.
    """
    with open(filename, 'rb') as f:
        size = f.seek(0, 2)
        f.seek(80)
        count = int.from_bytes(f.read(4), "little")
    return "binary" if size == 84 + 50 * count else "ascii"


def __READ_stlascii(stlFILENAME):
    '''
    Read mesh data in the form of an ascii <*.stl> file
    '''
    normals, vertices = [], []
    with open(stlFILENAME, encoding="utf-8-sig", errors="replace") as stream:
        name = stream.readline().strip()[6:] or "unnamed_object"
        for line in stream:
            fields = line.split()
            if fields[:2] == ["facet", "normal"]:
                values, target = fields[2:], normals
            elif fields[:1] == ["vertex"]:
                values, target = fields[1:], vertices
            else:
                continue
            if len(values) != 3:
                raise ValueError("STL coordinates require three numbers")
            target.append(tuple(map(float, values)))
    if not normals or len(vertices) != 3 * len(normals):
        raise ValueError("STL must contain three vertices per facet")
    return np.array(vertices).reshape(-1, 3, 3).transpose(0, 2, 1), np.array(normals), name


def __READ_stlbinary(stlFILENAME):
    '''
    Read mesh data in the form of an binary <*.stl> file
    '''
    import struct
    # Open the binary STL file
    fidIN = open(stlFILENAME,'rb')
    # Read the header
    fidIN.seek(80,0)                                   # Move to the last 4 bytes of the header
    facetcount = struct.unpack('I',fidIN.read(4))[0]   # Read the number of facets (uint32:'I',4 bytes)

    # Initialise arrays into which the STL data will be loaded:
    coordN  = np.zeros((facetcount,3))
    coordV = np.zeros((facetcount,3,3))
    # Read the data for each facet:
    for loopF in np.arange(0,facetcount):
        tempIN = struct.unpack(12*'f',fidIN.read(4*12))# Read the data of each facet (float:'f',4 bytes)
        coordN[loopF,:]    = tempIN[0:3]   # x,y,z components of the facet's normal vector
        coordV[loopF,:,0] = tempIN[3:6]   # x,y,z coordinates of vertex 1
        coordV[loopF,:,1] = tempIN[6:9]   # x,y,z coordinates of vertex 2
        coordV[loopF,:,2] = tempIN[9:12]  # x,y,z coordinates of vertex 3 
        fidIN.read(2);   # Move to the start of the next facet.  Using file.read is much quicker than using seek 
    
    fidIN.close()
    return [coordV,coordN]


class Voxel:
    """
    Voxel class.  
    1. pvoxel.Voxel(x,y,z)
    2. pvoxel.Voxel() and then Voxel.initSize(x, y, z)
    """
    def __init__(self,*size):
        """
        Voxel class initializtion function
        """
        self._Nx, self._Ny, self._Nz = size or (0, 0, 0)
        self._voxelgrid = None
        self._nnod = 0
        self._nele = 0
        self.__meshXmin = 0
        self.__meshXmax = 0
        self.__meshYmin = 0
        self.__meshYmax = 0
        self.__meshZmin = 0
        self.__meshZmax = 0
    
    @property
    def Nx(self):
        return self._Nx
    @property
    def Ny(self):
        return self._Ny
    @property
    def Nz(self):
        return self._Nz

    @property
    def gridCOx(self):
        return self._gridCOx
    @property
    def gridCOy(self):
        return self._gridCOy
    @property
    def gridCOz(self):
        return self._gridCOz
    @property
    def voxelgrid(self):
        """
        Voxel.voxelgrid  ———— Grid array of all nodes
        """
        return self._voxelgrid
    @property
    def nnod(self):
        """
        Voxel.nnod  ———— Number of all nodes
        """
        return self._nnod
    @property
    def nele(self):
        """
        Voxel.ele  ———— Number of all cube elements
        """
        return self._nele
    @property
    def ele_nod(self):
        """
        Voxel.ele_nod  ———— Element array store node-tags (int32, begins with 0)
        ([e1n1,e1n2,...,e1n8],
         [e2n1,e2n2,...,e2n8],...) 
        """
        return self._ele_nod
    @property
    def nod_coor(self):
        """
        Voxel.nod_coor  ———— Relative coordinates of nodes (int32, begins with 0)
        ([n1x,n1y,n1z],
         [n2x,n2y,n2z],...)
        """
        return self._nod_coor
    @property
    def nod_coor_abs(self):
        """
        Voxel.nod_coor  ———— Absolute coordinates of nodes (int32, begins with bbox.min)
        ([n1x,n1y,n1z],
         [n2x,n2y,n2z],...)
        """
        return self._nod_coor_abs
    
    def initSize(self, x, y, z):
        """
        initialize grid size with int values "x" "y" "z"
        """
        self._Nx = x
        self._Ny = y
        self._Nz = z

    
    def VOXELISE(self, mesharg, ray="xyz", parallel=False, bounds=None):
        """
        Voxelise a 3D triangular-polygon mesh. parameter "mesharg" is a filename of <.stl> file
        or a numpy.ndarray stored all triangular-polygon mesh

        Return a numpy.ndarray(int) "voxelgrid" and active property bellow:

        "gridCOx",  "gridCOy",  "gridCOz"
        """
        if min(self._Nx, self._Ny, self._Nz) < 1:
            raise ValueError("Grid dimensions must be positive")
        if not ray or not set(ray) <= set("xyz") or len(set(ray)) != len(ray):
            raise ValueError("ray must contain distinct axes from xyz")
        mesh = Read_stl(mesharg)[0] if isinstance(mesharg, str) else np.asarray(mesharg)
        if mesh.ndim != 3 or mesh.shape[1:] != (3, 3) or not mesh.size or not np.isfinite(mesh).all():
            raise ValueError("Mesh must contain finite triangles")
        lower, upper = mesh.min(axis=(0, 2)), mesh.max(axis=(0, 2))
        if bounds is not None:
            box = np.asarray(bounds, dtype=float)
            if (box.shape != (2, 3) or not np.isfinite(box).all()
                    or np.any(box[0] >= box[1]) or np.any(box[0] > lower) or np.any(box[1] < upper)):
                raise ValueError("Bounding box must fully contain the mesh and have positive finite sizes")
            lower, upper = box
        if np.any(upper <= lower):
            raise ValueError("Grid must have positive extent on every axis")
        self.__meshXmin, self.__meshYmin, self.__meshZmin = lower
        counts = (self._Nx, self._Ny, self._Nz)
        self._spacing = (upper - lower) / (np.asarray(counts) + (0.5 if bounds is None else 0.0))
        centers = [lo + (np.arange(count) + 0.5) * step for lo, count, step in zip(lower, counts, self._spacing)]
        self._gridCOx, self._gridCOy, self._gridCOz = centers
        # Boundary samples participate in ambiguous-ray correction, but are never returned.
        padded = [np.r_[lo, axis, hi] for lo, axis, hi in zip(lower, centers, upper)]
        votes = np.zeros(counts, dtype=np.uint8)
        for axis in ray:
            order = {"x": (1, 2, 0), "y": (2, 0, 1), "z": (0, 1, 2)}[axis]
            gx, gy, gz = (padded[i] for i in order)
            oriented = mesh if axis == "z" else mesh[:, order, :]
            sampled = _VOXELISE(gx, gy, gz, oriented, parallel)
            votes += sampled[1:-1, 1:-1, 1:-1].transpose(np.argsort(order))
        grid = votes >= (len(ray) + 1) // 2
        # Keep the existing singleton direction dimension for single-axis callers.
        self._voxelgrid = grid[..., None] if len(ray) == 1 else grid
        return self._voxelgrid


    
    def gen_vox_info(self):
        """
        generate voxel mesh info for graph show. 
        call this function to active property bellow:

        "nnod",  "nele",  "ele_nod",  "nod_coor",  "nod_coor_abs"
        """
        if PYPRINT:
            print("gen_vox_info start")
        if not isinstance(self._voxelgrid, np.ndarray):
            print("voxelgrid is not generated, run Voxel.VOXELISE first !!!")
            return
        
        ele_vox = self._voxelgrid.reshape(self._Nx, self._Ny, self._Nz).transpose((2,1,0))
        self._nele = len(np.nonzero(ele_vox)[0])
        
        NX, NY, NZ = ele_vox.shape
        
        # compute the node vox matrix
        nod_vox = np.zeros((NX+1, NY+1, NZ+1))
        cube = np.array([[0,0,0],[1,0,0],[1,1,0],[0,1,0],[0,0,1],[1,0,1],[1,1,1],[0,1,1]])
        for c in cube:    
            nod_vox[c[0]:NX+c[0],:,:][:,c[1]:NY+c[1],:][:,:,c[2]:NZ+c[2]] = nod_vox[c[0]:NX+c[0],:,:][:,c[1]:NY+c[1],:][:,:,c[2]:NZ+c[2]] + ele_vox
            
        
        self._nnod = len(np.nonzero(nod_vox)[0])
        print("  nele:",self._nele,"nnod:",self._nnod)
        nod_vox = nod_vox > 0
        
        
        nod_order = np.zeros((NX+1, NY+1, NZ+1))
        # Generate the node matrix with global order
        nod_order[nod_vox] = range(self._nnod)
        
        
        
        cube_g = np.array([[1,1,1],[1,0,1],[1,0,0],[1,1,0],[0,1,1],[0,0,1],[0,0,0],[0,1,0]])
        ele_nod_global = np.zeros((NX*NY*NZ,8), dtype='int32')
        
        # Loop all elements and record the nodes order
        for i in range(8):
            ele_nod_i = nod_order[cube_g[i][0]:NX+cube_g[i][0],:,:][:,cube_g[i][1]:NY+cube_g[i][1],:][:,:,cube_g[i][2]:NZ+cube_g[i][2]]
            ele_nod_global[:,i] = ele_nod_i.flatten()
        self._ele_nod = ele_nod_global[(ele_vox>0).flatten(),:]
        
        
        # compute the coordinates of nodes
        nod_x, nod_y, nod_z = np.meshgrid(range(NY+1), range(NX+1), range(NZ+1))
        
        
        self._nod_coor = np.zeros((self._nnod, 3),dtype='int32')
        self._nod_coor[:,1] = nod_x[nod_vox]
        self._nod_coor[:,2] = nod_y[nod_vox]
        self._nod_coor[:,0] = nod_z[nod_vox]

        origin = (self.__meshXmin, self.__meshYmin, self.__meshZmin)
        self._nod_coor_abs = origin + self._nod_coor * self._spacing

        if PYPRINT:
            print("gen_vox_info finished")
        
        return


    def save_mesh(self, filename):
        """
        save voxel mesh into <.inp> file. 
        
        Absolute coordinates of nodes will be write
        """
        exp = filename.split(".")[-1]
        if (exp == "inp"):
            meshWriter.write_inp(filename, 12, self._nod_coor_abs, self._ele_nod)
        elif (exp == "vtk"):
            meshWriter.write_vtk(filename, 12, self._nod_coor_abs, self._ele_nod)
        elif (exp == "vtu"):
            meshWriter.write_vtu(filename, 12, self._nod_coor_abs, self._ele_nod)

        return



def _owns_edge(edge, dx, dy, sign):
    # Orient the top-left rule consistently for either triangle winding.
    inclusive = (sign * dy > 0) | ((dy == 0) & (sign * dx < 0))
    return (sign * edge > 0) | ((edge == 0) & inclusive)


def _ray_hit_depths(triangles, x, y, depth_origin):
    """Sort half-open triangle crossings, retaining both hits at a tangency."""
    ax, bx, cx = (triangles[:, 0, :] - x).T
    ay, by, cy = (triangles[:, 1, :] - y).T
    area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
    sign = np.sign(area)
    ab = ax * by - ay * bx
    bc = bx * cy - by * cx
    ca = cx * ay - cy * ax
    inside = ((area != 0) & _owns_edge(ab, bx - ax, by - ay, sign)
              & _owns_edge(bc, cx - bx, cy - by, sign)
              & _owns_edge(ca, ax - cx, ay - cy, sign))
    az, bz, cz = triangles[inside, 2, :].T
    u = ca[inside] / area[inside]
    v = ab[inside] / area[inside]
    return np.sort((az - depth_origin) + u * (bz - az) + v * (cz - az))


def _VOXELISE(gx, gy, gz, mesh, parallel=False):
    minima, maxima = mesh.min(axis=2), mesh.max(axis=2)
    origin = minima[:, 2].min()
    depths = gz - origin
    xs = np.flatnonzero((gx >= minima[:, 0].min()) & (gx <= maxima[:, 0].max()))
    ys = np.flatnonzero((gy >= minima[:, 1].min()) & (gy <= maxima[:, 1].max()))

    def scan_row(y):
        slab = np.zeros((gx.size, gz.size), dtype=bool)
        ambiguous = []
        row = np.flatnonzero((minima[:, 1] <= gy[y]) & (gy[y] <= maxima[:, 1]))
        for x in xs:
            faces = row[(minima[row, 0] <= gx[x]) & (gx[x] <= maxima[row, 0])]
            if not faces.size:
                continue
            hits = _ray_hit_depths(mesh[faces], gx[x], gy[y], origin)
            if hits.size % 2:
                ambiguous.append((x, y))
                continue
            for entry, exit_depth in zip(hits[::2], hits[1::2]):
                slab[x] |= (entry < depths) & (depths < exit_depth)
        return y, slab, ambiguous

    grid = np.zeros((gx.size, gy.size, gz.size), dtype=bool)
    workers = min(len(ys), max(1, NUM_CORES // 2))
    if parallel and workers > 1:
        rows = Parallel(n_jobs=workers, return_as="generator")(delayed(scan_row)(y) for y in ys)
    else:
        rows = map(scan_row, ys)
    corrections = []
    for y, slab, ambiguous in rows:
        grid[:, y, :] = slab
        corrections.extend(ambiguous)
    for x, y in corrections:
        neighbors = grid[max(0, x - 1):x + 2, max(0, y - 1):y + 2, :]
        votes = np.count_nonzero(neighbors, axis=(0, 1)) - grid[x, y, :]
        grid[x, y, votes >= 4] = True
    return grid


if __name__=="__main__":
    import warnings
    warnings.filterwarnings("ignore")
    
    datapath="../modeldata"
    datapath = os.path.abspath(datapath)+"/"
    filename = os.path.join(datapath,"test.stl")
    meshVertexs = Read_stl(filename)[0]

    import time
    mvoxel = Voxel(120,120,120)
    start=time.time()
    mvoxel.VOXELISE(meshVertexs,"xyz",True)
    print('Python Voxelise time(P): {:6f}'.format(time.time()-start))

    mvoxel2 = Voxel(120,120,120)
    start=time.time()
    mvoxel2.VOXELISE(meshVertexs,"xyz",False)
    print('Python Voxelise time(S): {:6f}'.format(time.time()-start))

