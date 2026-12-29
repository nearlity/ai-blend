"""Rigid, two-handed shaft in the evaluated camera space. No inference dependencies."""
import numpy as np

if __package__:
    from . import previs_prop_fit as fit
else:
    import previs_prop_fit as fit


def solve(obs,lens,points,indices,lengths,faces,radius,rate):
    """Keep the proximal end on the moving face and use one axis for both contacts."""
    shoulders = points[:,indices]
    head = points[:,4]
    width = fit.unit(points[:,0]-points[:,1])
    up = fit.unit(points[:,5]-points[:,6])
    front = fit.unit(np.cross(width,up))
    face = fit.unit(faces)
    mouth = head+face*(radius+.003)
    # Projected line direction is stable through the close crop, even
    # though the visible length is a lower bound once the far end exits.
    delta = fit.unit(obs[:,2:4]-obs[:,:2])
    projected = fit.unit(fit.smooth(np.column_stack((delta*[1.,-1.],np.zeros(len(obs)))),rate*.060))
    view = fit.unit(-mouth)
    # Increasing depth toward the viewer foreshortens the shaft. Using the
    # actual mouth ray keeps that change in the same image line.
    daylight = np.clip(np.sum(front*view,axis=1,keepdims=True),0.,1.)
    axis = fit.unit(projected+view*(.10+.40*daylight)+.22*front)
    scale = float(np.median(lengths.sum(2))/.58)
    tip = .485*scale
    offsets = tip*np.array([.42,.755])
    # Keep the instrument in front of the torso, even when one shoulder
    # is nearer the camera. Both original forearms share this rigid line.
    for _ in range(4):
        axis = fit.unit(axis+front*np.maximum(0.,.40-np.sum(axis*front,axis=1,keepdims=True)))
        axis = fit.unit(axis+face*np.maximum(0.,.32-np.sum(axis*face,axis=1,keepdims=True)))
        target = mouth[:,None]+axis[:,None]*offsets[None,:,None]
        reach = np.linalg.norm(target-shoulders,axis=2)
        excess = np.maximum(0.,reach-lengths.sum(2)*.97)
        axis = fit.unit(axis-np.sum(fit.unit(target-shoulders)*excess[:,:,None],axis=1)/tip)
    signs = np.array([1.-2*i for i in indices])[None,:,None]
    poles = shoulders+scale*(.43*signs*width[:,None]-.60*up[:,None]-.09*front[:,None])
    return mouth,axis,fit.smooth(poles,rate*.045),tip,offsets

