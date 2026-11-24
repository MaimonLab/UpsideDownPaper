import pandas as pd
from matplotlib import pyplot as plt
import matplotlib.gridspec as gridspec

from scipy.spatial.transform import Rotation as R
from matplotlib.colors import LightSource
import plotting_help as ph

ls = LightSource(azdeg=45, altdeg=70)


import numpy as np


def angle_between_vectors(u, v, normal=None, degrees=False):
    u = np.asarray(u, dtype=float)
    v = np.asarray(v, dtype=float)

    u /= np.linalg.norm(u)
    v /= np.linalg.norm(v)

    dot = np.clip(np.dot(u, v), -1.0, 1.0)

    if normal is None:
        angle = np.arccos(dot)
    else:
        normal = np.asarray(normal, dtype=float)
        normal /= np.linalg.norm(normal)

        sin = np.dot(np.cross(u, v), normal)
        angle = np.arctan2(sin, dot)
        if angle < 0:
            angle += 2 * np.pi

    if degrees:
        angle = np.degrees(angle)

    return angle


def get_arc_points(u,
                   v,
                   radius=0.5,
                   n_points=100,
                   axis=None,
                   clockwise=False):
    """
    Parameters
    ----------
    axis : 3-vector
        Normal of the plane in which the arc should lie.
        If None, uses cross(u,v) (old behavior).

    clockwise : bool
        If True, draw the clockwise arc around axis.
        Otherwise draw the counter-clockwise arc.
    """

    u = np.asarray(u, float)
    v = np.asarray(v, float)

    u /= np.linalg.norm(u)
    v /= np.linalg.norm(v)

    # ----------------------------------------------------------
    # Rotation axis
    # ----------------------------------------------------------
    if axis is None:
        axis = np.cross(u, v)
        n = np.linalg.norm(axis)
        if n < 1e-10:
            return None
        axis /= n
    else:
        axis = np.asarray(axis, float)
        axis /= np.linalg.norm(axis)

    # ----------------------------------------------------------
    # Signed angle in [0,2π)
    # ----------------------------------------------------------
    x = np.dot(u, v)
    y = np.dot(axis, np.cross(u, v))

    angle = np.arctan2(y, x)

    if angle < 0:
        angle += 2 * np.pi

    if clockwise:
        angle = 2 * np.pi - angle

    angles = np.linspace(0, angle, n_points)

    pts = np.empty((n_points, 3))

    sign = -1 if clockwise else 1

    for i, a in enumerate(angles):
        rot = R.from_rotvec(sign * axis * a)
        pts[i] = rot.apply(u) * radius

    return pts


# ------------------------------------------------------------
# Shaded angle sector (pie slice in 3D)
# ------------------------------------------------------------
def get_angle_sector(u,
                     v,
                     origin,
                     radius=0.5,
                     n_r=30,
                     n_theta=60,
                     axis=None,
                     clockwise=False):

    u = np.asarray(u, float)
    v = np.asarray(v, float)

    u /= np.linalg.norm(u)
    v /= np.linalg.norm(v)

    if axis is None:
        axis = np.cross(u, v)

    axis = np.asarray(axis, float)
    axis /= np.linalg.norm(axis)

    x = np.dot(u, v)
    y = np.dot(axis, np.cross(u, v))

    angle = np.arctan2(y, x)

    if angle < 0:
        angle += 2*np.pi

    if clockwise:
        angle = 2*np.pi - angle
        sign = -1
    else:
        sign = 1

    r_vals = np.linspace(0, radius, n_r)
    theta_vals = np.linspace(0, angle, n_theta)

    R_grid, Theta_grid = np.meshgrid(r_vals, theta_vals)

    X = np.zeros_like(R_grid)
    Y = np.zeros_like(R_grid)
    Z = np.zeros_like(R_grid)

    for i in range(n_theta):
        rot = R.from_rotvec(sign * axis * Theta_grid[i, 0])

        direction = rot.apply(u)

        for j in range(n_r):
            p = R_grid[i, j] * direction
            X[i, j], Y[i, j], Z[i, j] = p

    X += origin[0]
    Y += origin[1]
    Z += origin[2]

    return X, Y, Z


def plot_arc_and_shade(v1,
                       v2,
                       origin,
                       color,
                       ax,
                       axis=None,
                       clockwise=False,
                       alpha=0.3,
                       ls=None,
                       lw=1):

    radius = 0.3
    arc = get_arc_points(
        v1,
        v2,
        radius=radius,
        axis=axis,
        clockwise=clockwise,
    )

    if arc is not None:
        arc = arc + origin
        ax.plot(
            arc[:,0],
            arc[:,1],
            arc[:,2],
            color=color,
            linewidth=lw,
            ls=ls,
        )

    X,Y,Z = get_angle_sector(
        v1,
        v2,
        origin,
        radius=radius,
        axis=axis,
        clockwise=clockwise,
    )

    ax.plot_surface(
        X,
        Y,
        Z,
        alpha=alpha,
        color=color,
        shade=False,
    )


def project_vector_onto_plane(v, n):
    """
    Projects a vector v onto a plane defined by its normal vector n.
    """
    v = np.array(v)
    n = np.array(n)

    # Calculate the projection of v onto the normal vector n
    proj_n = (np.dot(v, n) / np.dot(n, n)) * n

    # Subtract the normal component to get the vector in the plane
    return v - proj_n



def rotate_x_into_frame(frame_a, frame_b, tol=1e-10):
    """
    frame_a: [x, y, z]         -- orthogonal axes of the frame to rotate
    frame_b: [one, two, three] -- orthogonal axes of the target frame

    Rotates frame_a about an axis perpendicular to both z and `three`
    so that z ends up pointing along `three`.

    Returns
    -------
    x_rot : the rotated x vector (lies in the one-two plane)
    axis  : unit rotation axis, perpendicular to both z and three
    """
    x, y, z = (np.asarray(v, dtype=float) for v in frame_a)
    _, _, three = (np.asarray(v, dtype=float) for v in frame_b)

    z_hat = z / np.linalg.norm(z)
    t_hat = three / np.linalg.norm(three)

    cross = np.cross(z_hat, t_hat)
    sin_a = np.linalg.norm(cross)
    cos_a = np.dot(z_hat, t_hat)

    if sin_a > tol:
        # General case: axis is z x three, normalized
        axis = cross / sin_a
        angle = np.arctan2(sin_a, cos_a)
    else:
        # z and three are parallel or antiparallel: z x three = 0, so any
        # axis perpendicular to z works. Use x with its z component removed
        # (just x for an orthogonal frame).
        perp = x - np.dot(x, z_hat) * z_hat
        if np.linalg.norm(perp) < tol:
            perp = y - np.dot(y, z_hat) * z_hat
        axis = perp / np.linalg.norm(perp)
        angle = 0.0 if cos_a > 0 else np.pi

    # Sanity check: axis is perpendicular to both z and three
    assert abs(np.dot(axis, z_hat)) < 1e-8 and abs(np.dot(axis, t_hat)) < 1e-8

    # Rodrigues' rotation formula about the unit axis
    x_rot = (x * np.cos(angle)
             + np.cross(axis, x) * np.sin(angle)
             + axis * np.dot(axis, x) * (1 - np.cos(angle)))

    return x_rot, axis



def draw_3d_arrow(ax, start, direction,
                  length=1.0,
                  shaft_radius=0.015,
                  head_radius=0.05,
                  head_length=0.2,
                  color='blue',
                  dashed=False,
                  n_dashes=6,
                  dash_fraction=0.65,
    alpha=1
):

    start = np.asarray(start, dtype=float)
    direction = np.asarray(direction, dtype=float)

    if length is None:
        length = np.linalg.norm(direction)

    direction /= np.linalg.norm(direction)
    shaft_length = length - head_length

    # ------------------------------------------------------------------
    # Construct orthonormal basis
    # ------------------------------------------------------------------
    not_dir = np.array([1.0, 0.0, 0.0])
    if np.abs(np.dot(direction, not_dir)) > 0.99:
        not_dir = np.array([0.0, 1.0, 0.0])

    v = np.cross(direction, not_dir)
    v /= np.linalg.norm(v)
    w = np.cross(direction, v)

    # ------------------------------------------------------------------
    # Helper for drawing one cylinder
    # ------------------------------------------------------------------
    def draw_cylinder(z0, z1):

        theta = np.linspace(0, 2*np.pi, 30)
        z = np.linspace(z0, z1, 2)
        theta, z = np.meshgrid(theta, z)

        X = shaft_radius * np.cos(theta)
        Y = shaft_radius * np.sin(theta)
        Z = z

        cyl = (
                start[:, None, None]
                + direction[:, None, None] * Z
                + v[:, None, None] * X
                + w[:, None, None] * Y
        )

        ax.plot_surface(
            cyl[0], cyl[1], cyl[2],
            color=color,
            shade=False,
            lightsource=ls,
            alpha=alpha

        )

    # ------------------------------------------------------------------
    # Shaft
    # ------------------------------------------------------------------
    if dashed:

        period = shaft_length / n_dashes
        dash_len = dash_fraction * period

        for i in range(n_dashes):

            z0 = i * period
            z1 = min(z0 + dash_len, shaft_length)

            if z1 > z0:
                draw_cylinder(z0, z1)

    else:

        draw_cylinder(0.0, shaft_length)

    # ------------------------------------------------------------------
    # Cone
    # ------------------------------------------------------------------
    theta = np.linspace(0, 2*np.pi, 30)
    z = np.linspace(0, head_length, 12)
    theta, z = np.meshgrid(theta, z)

    r = head_radius * (1 - z / head_length)

    X = r * np.cos(theta)
    Y = r * np.sin(theta)
    Z = z + shaft_length

    cone = (
            start[:, None, None]
            + direction[:, None, None] * Z
            + v[:, None, None] * X
            + w[:, None, None] * Y
    )

    ax.plot_surface(
        cone[0], cone[1], cone[2],
        color=color,
        shade=False,
        lightsource=ls,
        alpha=alpha
    )


def plot_disk(ax, origin, u, v, radius=1.0,
              color='#A17E57', alpha=0.10,
              n_theta=80, n_r=20):

    origin = np.asarray(origin)
    u = np.asarray(u) / np.linalg.norm(u)
    v = np.asarray(v) / np.linalg.norm(v)

    theta = np.linspace(0, 2*np.pi, n_theta)
    r = np.linspace(0, radius, n_r)

    R, Theta = np.meshgrid(r, theta)

    X = origin[0] + R*np.cos(Theta)*u[0] + R*np.sin(Theta)*v[0]
    Y = origin[1] + R*np.cos(Theta)*u[1] + R*np.sin(Theta)*v[1]
    Z = origin[2] + R*np.cos(Theta)*u[2] + R*np.sin(Theta)*v[2]

    ax.plot_surface(X, Y, Z,
                    color=color,
                    alpha=alpha,
                    shade=False,
                    lightsource=ls
                    )


def setup_figure(viewing_angle):
    fig = plt.figure(1,figsize=[2,2],dpi=300,layout='constrained')
    ax = fig.add_subplot(projection='3d')

    ax.set_proj_type('ortho')
    # Formatting
    ax.set_xlim([-1.5, 1.5])
    ax.set_ylim([-1.5, 1.5])
    ax.set_zlim([-0.5, 2.5])
    ax.set_box_aspect([1, 1, 1])  # true 3D proportions

    if viewing_angle is not None:
        # elev, azim, roll, default is 30,-60,0
        ax.view_init(viewing_angle[0], viewing_angle[1], viewing_angle[2])

    ax.set_axis_off()

    return ax


def get_reference_frames(origin_ego,rot_vec):
    origin = np.array([0, 0, 0])
    # Allocentric coordinate frame
    # one = np.array([1, 0, 0])
    # two = np.array([0, 1, 0])
    # three = np.array([0, 0, 1])

    one = np.array([1, 0, 0])
    two = np.array([0, -1, 0])
    three = np.array([0, 0, -1])


    if origin_ego is None:
        origin_ego = np.array([0, 0, 1.75])
    else:
        origin_ego=np.array(origin_ego)


    # Rotation of egocentric reference frame
    if rot_vec is None:
        rot_vec=np.array([0,np.pi/4,np.pi/4])

    r = R.from_euler('xyz', rot_vec)
    rot_matrix = r.as_matrix()
    x = rot_matrix @ one
    y = rot_matrix @ two
    z = rot_matrix @ three

    return origin, one, two, three, origin_ego, x, y, z

def plot_reference_frames(rot_vec=None,origin_ego=None,viewing_angle=None):

    ax= setup_figure(viewing_angle)

    origin, one, two, three, origin_ego, x, y, z = get_reference_frames(origin_ego,rot_vec)


    # draw allo frame
    draw_3d_arrow(ax, start=origin,direction=one, color='red')
    draw_3d_arrow(ax, start=origin,direction=two, color='#8B5E3C')
    draw_3d_arrow(ax, start=origin,direction=three, color='blue')

    # plot allo plane
    plot_disk(ax, origin, one, two)


    # draw ego frame
    draw_3d_arrow(ax, start=origin_ego, direction=x, color='#4AA39C')
    draw_3d_arrow(ax, start=origin_ego,direction=y, color='k')
    draw_3d_arrow(ax, start=origin_ego,direction=z, color='k')

    # plot ego frame
    plot_disk(ax, origin_ego, x, y,color='#2E3192')


    return ax


def plot_AH(rot_vec=None, origin_ego=None,viewing_angle=None,simple=False):
    ax= setup_figure(viewing_angle)

    origin, one, two, three, origin_ego, x, y, z = get_reference_frames(origin_ego,rot_vec)

    # draw allo frame
    # draw_arrow_with_filled_head(ax, origin, one, color='red')
    draw_3d_arrow(ax, start=origin,direction=one, color='red')
    # if not simple:
        # draw_arrow_with_filled_head(ax, origin, two, color='grey')
        # draw_3d_arrow(ax, start=origin,direction=two, color='grey')
        # draw_arrow_with_filled_head(ax, origin, three, color='blue')

    plot_disk(ax, origin, one, two)

    # draw ego frame
    # draw_arrow_with_filled_head(ax, origin_ego, x, color='#4AA39C')
    draw_3d_arrow(ax, start=origin_ego, direction=x, color='#4AA39C')
    if not simple:
        # draw_arrow_with_filled_head(ax, origin_ego, y, color='k')
        draw_3d_arrow(ax, start=origin_ego,direction=y, color='k')
        # draw_arrow_with_filled_head(ax, origin_ego, z, color='k')
        draw_3d_arrow(ax, start=origin_ego,direction=z, color='k')

    plot_disk(ax, origin_ego, x, y,color='#2E3192')


    proj_x = project_vector_onto_plane(x,three)

    # draw_arrow_with_filled_head(ax, origin, proj, color='#4AA39C',ls=':')
    draw_3d_arrow(ax,origin,proj_x,color='#4AA39C',dashed=True,dash_fraction=0.4,length=None)
    plot_arc_and_shade(proj_x,one,origin,color='#4AA39C',ax=ax,ls=':',lw=0.1)


    print(np.rad2deg(angle_between_vectors(proj_x,one)))

    return ax



def plot_EC(rot_vec=None, origin_ego=None,viewing_angle=None,simple=False):

    ax= setup_figure(viewing_angle)

    origin, one, two, three, origin_ego, x, y, z = get_reference_frames(origin_ego,rot_vec)

    # draw allo frame
    draw_3d_arrow(ax, start=origin,direction=one, color='red')
    # if not simple:
    #     draw_3d_arrow(ax, start=origin,direction=two, color='grey')
        # draw_arrow_with_filled_head(ax, origin, three, color='blue')
    plot_disk(ax, origin, one, two)

    # draw ego frame
    draw_3d_arrow(ax, start=origin_ego, direction=x, color='#4AA39C')
    if not simple:
        # draw_arrow_with_filled_head(ax, origin_ego, y, color='k')
        draw_3d_arrow(ax, start=origin_ego,direction=y, color='k')
        # draw_arrow_with_filled_head(ax, origin_ego, z, color='k')
        draw_3d_arrow(ax, start=origin_ego,direction=z, color='k')
    # draw_3d_arrow(ax, start=origin_ego,direction=z, color='k')
    plot_disk(ax, origin_ego, x, y,color='#2E3192')


    proj_one = project_vector_onto_plane(one,z)


    # # this is old, but works
    # rotated_one, perpendicular_axis = rotate_into_plane(one,z,one,z)


    draw_3d_arrow(ax,origin_ego,proj_one,color='red',dashed=True,dash_fraction=0.4,length=None)
    plot_arc_and_shade(proj_one,x,origin_ego,color='red',ax=ax,ls=':',lw=0.1)

    print(np.rad2deg(angle_between_vectors(proj_one,x)))
    #
    #
    #
    # # plot rotation axis, in this case perpendicular to z and one
    #
    # draw_3d_arrow(ax, start=-perpendicular_axis,
    #               direction=perpendicular_axis,length=2, color='grey',dashed=True,n_dashes=12,dash_fraction=0.6,shaft_radius=0.01,
    #               head_radius=0.03,
    #               head_length=0.2,)

    return ax


def plot_TA(rot_vec=None, origin_ego=None,viewing_angle=None,simple=False,draw_rotation=False):

    ax= setup_figure(viewing_angle)

    origin, one, two, three, origin_ego, x, y, z = get_reference_frames(origin_ego,rot_vec)



    # draw allo frame
    draw_3d_arrow(ax, start=origin,direction=one, color='red')
    draw_3d_arrow(ax, start=origin,direction=three, color='blue')
    if not simple:
        draw_3d_arrow(ax, start=origin,direction=two, color='grey')
        # draw_arrow_with_filled_head(ax, origin, three, color='blue')

    plot_disk(ax, origin, one, two)

    draw_3d_arrow(ax, start=origin, direction=x, color='#4AA39C')
    if draw_rotation:
        draw_3d_arrow(ax, start=origin, direction=z, color='k')


    # draw ego frame
    draw_3d_arrow(ax, start=origin_ego, direction=x, color='#4AA39C')
    # draw_3d_arrow(ax, start=origin_ego,direction=y, color='k')
    draw_3d_arrow(ax, start=origin_ego,direction=z, color='k')

    plot_disk(ax, origin_ego, x, y,color='#2E3192')

    # draw_3d_arrow(ax, origin_ego, one, color='red')
    # draw_3d_arrow(ax, origin_ego, three, color='blue')

    rotated_x, perpendicular_axis = rotate_x_into_frame([x,y,z],[one,two,three])

    # rotated_x, perpendicular_axis = rotate_into_plane(z,three,x,three)


    draw_3d_arrow(ax,origin,rotated_x,color='#4AA39C',dashed=True,dash_fraction=0.4)
    if draw_rotation:
        draw_3d_arrow(ax,origin,three,color='k',dashed=True,dash_fraction=0.4)
    plot_arc_and_shade(rotated_x,one,origin,color='#4AA39C',ax=ax,ls=':',lw=0.1)

    print(np.rad2deg(angle_between_vectors(rotated_x,one)))



    # plot rotation axis, in this case perpendicular to z and one

    draw_3d_arrow(ax, start=-perpendicular_axis,
                  direction=perpendicular_axis,length=2, color='grey',dashed=True,
                  n_dashes=12,dash_fraction=0.6,shaft_radius=0.01,alpha=0.5,
                  head_radius=0.03,
                  head_length=0,)

    return ax


def plot_LH(rot_vec=None, origin_ego=None,viewing_angle=None,simple=False):
    ax= setup_figure(viewing_angle)

    origin, one, two, three, origin_ego, x, y, z = get_reference_frames(origin_ego,rot_vec)

    print(np.rad2deg(angle_between_vectors(y,x)))
    arbitrary_angle = -y
    draw_3d_arrow(ax, start=origin_ego,direction=arbitrary_angle, color='orange')



    if not simple:
        draw_3d_arrow(ax, start=origin,direction=two, color='grey')


    # draw ego frame
    draw_3d_arrow(ax, start=origin_ego, direction=x, color='#4AA39C')
    plot_disk(ax, origin_ego, x, arbitrary_angle,color='#2E3192')



    plot_arc_and_shade(arbitrary_angle,x,origin_ego,color='orange',ax=ax,ls=':',lw=0.1)



def plot_model_angles(angles,fig=None):
    t=np.linspace(0,599,600)

    if fig=='5D':
        figsize=[3.8,4.5]
    else:
        figsize=[3.8,3.5]
    figure = plt.figure(1,figsize,dpi=ph.dpi)
    gs = gridspec.GridSpec(
        figure=figure, nrows=4, ncols=1, hspace=0.2
    )

    axes = np.empty((4, 1), dtype=object)
    for i in range(4):
        ax = plt.subplot(gs[i, 0])
        axes[i,0]=ax

    color='#4F78B0'
    lw=0.75
    plt_kwgs = {'color':color,'lw':lw,'clip_on':False}

    # flip the sign of all but the EC angles
    ph.circplot(t,-180*angles['AH']/np.pi,circ='y',args=plt_kwgs,ax=axes[0,0])
    ph.circplot(t,180*angles['EC']/np.pi,circ='y',args=plt_kwgs,ax=axes[1,0])
    ph.circplot(t,-180*angles['TA']/np.pi,circ='y',args=plt_kwgs,ax=axes[2,0])
    ph.circplot(t,-180*angles['LH']/np.pi,circ='y',args=plt_kwgs,ax=axes[3,0])


    for row in axes:
        ax=row[0]
        ax.set_xlim([0,600])
        ax.set_ylim([-180,180])
        ax.set_xticklabels([])
        ax.set_yticks([-180,0,180])
        ax.set_yticklabels(['-180º','0º','180º'])
        if fig in ['5D','S3A']:
            ax.axvspan(xmin=100,xmax=300,color='#EFEFEF',zorder=-10)
            ax.axvspan(xmin=400,xmax=600,color='#EFEFEF',zorder=-10)
            ax.vlines([100,200,300,400,500],ymin=-180,ymax=180,ls=':',color='k',lw=0.4)
        elif fig=="S3B":
            ax.axvspan(xmin=0,xmax=100,color='#EFEFEF',zorder=-10)
            ax.axvspan(xmin=200,xmax=400,color='#EFEFEF',zorder=-10)
            ax.axvspan(xmin=500,xmax=600,color='#EFEFEF',zorder=-10)
        ax.vlines([100,200,300,400,500],ymin=-180,ymax=180,ls=':',color='k',lw=0.4)

    ph.despine_axes(axes,['left','bottom'],adjust_spines_kws={'pad':0, 'lw':ph.axis_lw,'ticklen':ph.axis_ticklen})


def get_model_angles(fig='5D'):

    nSteps=6
    nAng = 100
    # ang = np.zeros(nSteps)

    if fig=='5D':
        angInit = 90 # facing east

        rots=['z',
              'x',
              'x',
              'z',
              'x',
              'x'
              ]

        ang = np.array([
                -90,
               90,
               89.99,
               -89.99,
               90,
               90])

    if fig=='S3A':
        angInit = 45 # facing north-east

        rots=['z',
              'x',
              'x',
              'z',
              'x',
              'x'
              ]

        ang = np.array([
            -90,
            90,
            89.99,
            -89.99,
            90,
            90])

    if fig=='S3B':
        angInit = 45 # facing north-east

        rots=['y',
              'z',
              'y',
              'y',
              'z',
              'y'
              ]

        ang = np.array([
            -90,
            90,
            -90,
            -90,
            89.9,
            -90])



    ang = np.pi*ang/180
    angInit = angInit*np.pi/180

    AH = np.zeros(nSteps*nAng)
    LH = np.zeros(nSteps*nAng)
    EC = np.zeros(nSteps*nAng)
    TA = np.zeros(nSteps*nAng)

    X = [1, 0, 0]
    Y = [0, 1, 0]
    Z = [0, 0, 1]

    x = X
    y = Y
    z = Z

    # axR = z.copy()
    # intial rotation is about yaw
    M = axang2rotm(z.copy(),angInit)
    x = M@x
    y = M@y
    z = M@z

    # some kinda bug since computeAngs should not need to pass angInit for LH...
    AH[0], LH[0], EC[0], TA[0] = computeAngs(angInit,x,y,z,0*z)

    for k in range(nSteps):
        # which body axis to rotate about at this step

        # axR = {0: y, 1: z, 2: y, 3: y, 4: z, 5: y}[k].copy()
        axR ={'x':x,'y':y,'z':z}[rots[k]].copy()

        if k == 0:
            jStart = 1
            dAng = ang[k] / (nAng - 1)
        else:
            jStart = 0
            dAng = ang[k] / nAng

        M = axang2rotm(axR, dAng)
        for j in range(jStart, nAng):
            i = k * nAng + j
            x, y, z = M @ x, M @ y, M @ z
            (AH[i], LH[i], EC[i], TA[i]) = computeAngs(
                LH[i - 1], x, y, z, axR * dAng)


    return  pd.DataFrame({'AH':AH, 'LH':LH, 'EC':EC, 'TA':TA})


def axang2rotm(axis, angle):
    """Rotation matrix from axis-angle (Rodrigues), same convention as MATLAB's axang2rotm."""
    axis = np.asarray(axis, dtype=float)
    axis = axis / np.linalg.norm(axis)
    x, y, z = axis
    K = np.array([[0, -z, y],
                  [z, 0, -x],
                  [-y, x, 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)


def computeAngs(lh0,x,y,z,w):
    eps = np.finfo(float).eps

    # azimuthal heading
    ah = np.atan2(x[1],x[0])

    # local compass/heading angle
    lh = lh0 + w @ z

    # I think this just wraps?
    lh = np.arctan2(np.sin(lh),np.cos(lh))

    # ego compass angle
    ec = np.arctan2(y[0],x[0])

    # tilted azimuth heading angle
    if (1-abs(z[2])>eps):
        ta = np.arctan2(x[1],x[0])-np.arctan2(y[2],x[2])+np.arctan2(y[2],x[2]*z[2])
    else:
        ta = -np.arctan2(y[0],x[0])
    ta = np.arctan2(np.sin(ta),np.cos(ta))

    # print(ah,lh,ec,ta)
    return ah,lh,ec,ta