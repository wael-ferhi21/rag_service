/** Express routes for connecting the Node.js backend to the Python AI Coach service. */
import { Router, Request, Response, NextFunction } from 'express';
import { ragService } from './ragService';
import { buildUserContext } from './userContextBuilder';

const router = Router();

// Replace this with your real JWT middleware.
function authenticate(req: Request, _res: Response, next: NextFunction) {
  // Example: req.user = decodedJwt;
  next();
}

router.post('/api/coach/chat', authenticate, async (req: Request, res: Response, next: NextFunction) => {
  try {
    const { message, sessionId } = req.body;
    const userId = (req as any).user?.id || req.body.userId;

    if (!userId || !message || !sessionId) {
      return res.status(400).json({ message: 'userId, sessionId and message are required' });
    }

    const userContext = await buildUserContext(userId);
    const result = await ragService.queryCoach(userId, sessionId, message, userContext);
    return res.json(result);
  } catch (error) {
    return next(error);
  }
});

router.delete('/api/coach/session/:sessionId', authenticate, async (req: Request, res: Response, next: NextFunction) => {
  try {
    const userId = (req as any).user?.id || req.body.userId;
    const { sessionId } = req.params;

    if (!userId || !sessionId) {
      return res.status(400).json({ message: 'userId and sessionId are required' });
    }

    const result = await ragService.clearSession(userId, sessionId);
    return res.json(result);
  } catch (error) {
    return next(error);
  }
});

export default router;
