/** HTTP client for the Python FastAPI RAG service. */
import axios from 'axios';

export interface RagResponse {
  answer: string;
  sources: string[];
  session_id?: string;
}

export class RagService {
  private readonly baseUrl: string;

  constructor(baseUrl = process.env.RAG_SERVICE_URL || 'http://localhost:8000') {
    this.baseUrl = baseUrl;
  }

  async queryCoach(
    userId: string,
    sessionId: string,
    message: string,
    userContext: Record<string, unknown>
  ): Promise<RagResponse> {
    const response = await axios.post<RagResponse>(`${this.baseUrl}/rag/query`, {
      user_id: userId,
      session_id: sessionId,
      message,
      user_context: userContext,
    });

    return response.data;
  }

  async clearSession(userId: string, sessionId: string): Promise<{ cleared: boolean }> {
    const response = await axios.delete<{ cleared: boolean }>(
      `${this.baseUrl}/rag/session/${userId}/${sessionId}`
    );
    return response.data;
  }
}

export const ragService = new RagService();
